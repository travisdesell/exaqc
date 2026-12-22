"""Batched hardware spot-check: how well do a genome's ACTIONS survive on a QPU?

The single-circuit probe (``run_on_ibm_hardware.py``) answers "does it run, and
what does one circuit cost?". This answers the question that actually decides
whether a hardware rollout is worth it: **across the states the policy actually
visits, how close are the hardware-decoded actions to the simulator ones?**

It:

1. rolls the genome out on the local simulator to capture N real observations,
2. builds the (bound) circuit for each and runs them all in **one** SamplerV2
   job (one queue wait, shared overhead -- far cheaper than N separate jobs),
3. decodes both the hardware and the exact-simulator probabilities into greedy
   actions and reports the per-observation and aggregate action error, plus the
   total QPU time consumed.

Standalone probe, run with your own IBM credentials; dry run by default (add
``--submit`` to use the QPU). See the sibling ``run_on_ibm_hardware.py`` for the
credential setup.

Example::

    python scripts/spot_check_on_ibm_hardware.py --genome_json <genome>.json \
        --name <account> --backend <backend> --n_observations 25 --shots 2048 --submit
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from loguru import logger  # noqa: E402

import run_on_ibm_hardware as probe  # noqa: E402 - reuse the probe's IBM helpers

from src.circuits.circuit import (  # noqa: E402
    CircuitGenome,
    QISKIT_CLASSICAL_REGISTER_NAME,
)
from src.examples.visualize_rl import resolve_environment  # noqa: E402
from src.trainer.reinforcement_trainer import (  # noqa: E402
    RLEnvironment,
    select_action,
)
from src.utils.genome_archive import (  # noqa: E402
    add_genome_source_arguments,
    check_genome_source_arguments,
    load_genome_dict,
)


def capture_observations(
    genome: CircuitGenome,
    environment: RLEnvironment,
    n_observations: int,
    seed: int,
) -> list[np.ndarray]:
    """Rolls the genome out on the simulator and collects observations.

    Runs the greedy policy in the environment (on the local simulator) and
    records the observations it encounters, so the spot-check tests the states
    the policy actually visits rather than arbitrary inputs. Resets and keeps
    going if an episode ends before ``n_observations`` are gathered.

    Args:
        genome: The initialized genome policy.
        environment: The :class:`RLEnvironment` to play in.
        n_observations: How many observations to collect.
        seed: Base seed for the environment resets.

    Returns:
        A list of ``n_observations`` raw observation arrays.
    """

    import gymnasium as gym

    gym_env = gym.make(environment.env_id, **(environment.env_kwargs or {}))
    observation, _ = gym_env.reset(seed=seed)
    observations: list[np.ndarray] = []
    resets = 0

    while len(observations) < n_observations:
        observations.append(np.asarray(observation, dtype=np.float32))
        action = select_action(genome, environment, observation, stochastic=False)
        observation, _, terminated, truncated, _ = gym_env.step(action)
        if terminated or truncated:
            resets += 1
            observation, _ = gym_env.reset(seed=seed + resets)

    gym_env.close()
    logger.info(
        f"captured {len(observations)} observations from {environment.env_id} "
        f"({resets} episode reset(s))"
    )
    return observations


def quantum_inputs_for(
    genome: CircuitGenome, environment: RLEnvironment, observation: np.ndarray
) -> list[float]:
    """Computes the circuit input values for one observation.

    Mirrors the forward path: the fixed ``environment.encode`` is applied first,
    then the genome's learnable encoder, yielding the values bound to the
    circuit's input ParameterVector.

    Args:
        genome: The initialized genome.
        environment: The environment (provides the fixed observation encoding).
        observation: A raw environment observation.

    Returns:
        The circuit input values (length ``genome.n_quantum_inputs()``).
    """

    with torch.no_grad():
        encoded = environment.encode(observation).unsqueeze(0)
        if genome.encoder is not None:
            quantum_inputs = genome.encoder(encoded, None).squeeze(0)
        else:
            quantum_inputs = encoded.squeeze(0)
    return [float(value) for value in quantum_inputs.tolist()]


def bind(genome: CircuitGenome, quantum_inputs: list[float]) -> "object":
    """Binds the circuit's input + weight parameters to concrete values.

    Args:
        genome: The initialized qiskit genome.
        quantum_inputs: The circuit input values for one observation.

    Returns:
        A fully-bound (parameter-free) qiskit circuit.
    """

    weight_values = [float(value) for value in genome.get_active_parameters_as_list()]
    binding: dict["object", float] = {}
    for parameter, value in zip(genome.qiskit_input_vector, quantum_inputs):
        binding[parameter] = value
    for parameter, value in zip(genome.weight_vector, weight_values):
        binding[parameter] = value
    return genome.qiskit_circuit.assign_parameters(binding)


def greedy_action(
    genome: CircuitGenome, probabilities: np.ndarray, environment: RLEnvironment
) -> np.ndarray:
    """Decodes a probability vector into the greedy (mean) action.

    Passes the probabilities through the genome's decoder, takes the policy
    portion's per-dimension mean (the greedy action for a continuous policy),
    and clips it to the environment's action bounds.

    Args:
        genome: The initialized genome (its decoder maps probs -> policy output).
        probabilities: A circuit output distribution (length ``2**n_output_qubits``).
        environment: The environment (action dimensionality and bounds).

    Returns:
        The greedy action as a float array of shape ``(n_actions,)``.
    """

    with torch.no_grad():
        probability_tensor = torch.tensor([probabilities], dtype=torch.float32)
        if genome.decoder is not None:
            output = genome.decoder(probability_tensor, None).squeeze(0)
        else:
            output = probability_tensor.squeeze(0)

    n_actions = environment.n_actions
    mean = output[:n_actions].numpy()
    if environment.action_low is not None:
        mean = np.clip(mean, environment.action_low, environment.action_high)
    return mean.astype(np.float32)


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the spot-check.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    add_genome_source_arguments(parser, json_help="Path to a genome JSON.")
    parser.add_argument("--token", default=None, help="IBM Cloud IAM API key.")
    parser.add_argument("--instance", default=None, help="Instance CRN.")
    parser.add_argument("--channel", default="ibm_quantum_platform")
    parser.add_argument("--name", default=None, help="Saved account name.")
    parser.add_argument(
        "--backend", default=None, help="Backend name (default: least busy)."
    )
    parser.add_argument(
        "--n_observations", type=int, default=25, help="Observations to test."
    )
    parser.add_argument("--shots", type=int, default=2048, help="Shots per circuit.")
    parser.add_argument(
        "--optimization_level", type=int, default=1, choices=[0, 1, 2, 3]
    )
    parser.add_argument("--budget_seconds", type=float, default=900.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env", default=None, help="Override the environment name.")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually run on the QPU. Without it, dry run (no QPU time).",
    )
    parser.add_argument("--logging_level", default="INFO")
    return parser


def main() -> None:
    """Runs the batched spot-check end to end per the parsed arguments.

    Returns:
        None. Logs the captured-observation count, the transpiled batch size,
        and -- with ``--submit`` -- the per-observation and aggregate action
        error between hardware and simulator, plus the QPU time consumed.
    """

    parser = build_parser()
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)
    check_genome_source_arguments(parser, args)

    service = probe.connect(args)

    # Rebuild the genome on the qiskit backend.
    serialized = load_genome_dict(args.genome_json, args.archive, args.genome_number)
    genome = CircuitGenome.from_dict(serialized)
    if genome.target != "qiskit":
        logger.info(f"retargeting genome from '{genome.target}' to 'qiskit'")
        genome.retarget("qiskit")
    genome.initialize_model()

    environment = resolve_environment(genome, args.env)
    backend = probe.pick_backend(service, args.backend)
    logger.info(f"target backend: {backend.name}")

    # Capture states the policy actually visits, then build + bind a circuit each.
    observations = capture_observations(
        genome, environment, args.n_observations, args.seed
    )
    inputs = [quantum_inputs_for(genome, environment, obs) for obs in observations]
    bound_circuits = [bind(genome, qin) for qin in inputs]

    # Exact (noiseless) reference distributions and actions.
    exact_probs = []
    exact_actions = []
    for qin in inputs:
        with torch.no_grad():
            probabilities = (
                genome.hybrid_model.quantum_layer(
                    torch.tensor([qin], dtype=torch.float32)
                )
                .squeeze(0)
                .numpy()
            )
        exact_probs.append(probabilities)
        exact_actions.append(greedy_action(genome, probabilities, environment))

    # Transpile the whole batch for the device.
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pass_manager = generate_preset_pass_manager(
        optimization_level=args.optimization_level,
        backend=backend,
        seed_transpiler=args.seed,
    )
    isa_circuits = pass_manager.run(bound_circuits)
    logger.info(
        f"transpiled {len(isa_circuits)} circuits; running them as ONE job "
        f"at {args.shots} shots each"
    )

    if not args.submit:
        logger.info(
            "DRY RUN -- not submitting to the QPU (no quantum time used). "
            "Re-run with --submit to run the batch on hardware."
        )
        return

    # --- one batched job on hardware --------------------------------------
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_circuits, shots=args.shots)
    logger.info(f"job id: {job.job_id()} -- waiting (this may queue) ...")
    result = job.result()

    n_outcomes = len(exact_probs[0])
    action_errors = []
    probability_tvds = []
    argmax_matches = 0
    for index in range(len(isa_circuits)):
        counts = getattr(
            result[index].data, QISKIT_CLASSICAL_REGISTER_NAME
        ).get_counts()
        hardware_probs = probe.counts_to_distribution(counts, n_outcomes)
        hardware_action = greedy_action(genome, hardware_probs, environment)

        action_errors.append(
            float(np.linalg.norm(hardware_action - exact_actions[index]))
        )
        probability_tvds.append(
            0.5 * float(np.abs(hardware_probs - exact_probs[index]).sum())
        )
        if int(hardware_probs.argmax()) == int(exact_probs[index].argmax()):
            argmax_matches += 1

    action_errors_array = np.asarray(action_errors)
    action_range = (
        float(np.mean(environment.action_high - environment.action_low))
        if environment.action_low is not None
        else None
    )

    logger.info("=" * 60)
    logger.info(f"spot-check over {len(isa_circuits)} visited states:")
    logger.info(
        f"  action L2 error (hardware vs simulator): "
        f"mean={action_errors_array.mean():.3f} "
        f"median={np.median(action_errors_array):.3f} "
        f"max={action_errors_array.max():.3f}"
    )
    if action_range:
        logger.info(
            f"  (for reference, mean action range per dim is ~{action_range:.2f})"
        )
    logger.info(
        f"  probability TVD: mean={np.mean(probability_tvds):.3f} "
        f"max={np.max(probability_tvds):.3f}"
    )
    logger.info(
        f"  argmax-outcome match: {argmax_matches}/{len(isa_circuits)} "
        f"({100 * argmax_matches / len(isa_circuits):.0f}%)"
    )

    usage_seconds = probe.read_usage_seconds(job)
    if usage_seconds is not None:
        per_circuit = usage_seconds / len(isa_circuits)
        logger.info(
            f"QPU time: {usage_seconds:.1f}s for the batch of {len(isa_circuits)} "
            f"circuits (~{per_circuit:.2f}s each when batched)"
        )
        logger.info(
            f"  this batch used ~{100 * usage_seconds / args.budget_seconds:.1f}% "
            f"of a {args.budget_seconds / 60:.0f}-minute budget"
        )
        logger.info(
            "  note: a closed-loop rollout cannot batch (one job per step), so it "
            "pays the per-job rate (~3s/step here), not the batched per-circuit rate"
        )


if __name__ == "__main__":
    main()
