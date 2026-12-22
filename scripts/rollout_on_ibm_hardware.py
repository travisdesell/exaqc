"""Closed-loop RL rollout of a genome on IBM Quantum hardware.

Runs the evolved policy in its environment with **every action chosen by a real
QPU**: each step binds the current observation into the circuit, runs it in a
Qiskit Runtime ``Session`` (so the QPU stays reserved between steps rather than
re-queuing), decodes the measured distribution into an action, and steps the
environment -- until the episode ends, ``--max_steps`` is reached, or the device
refuses a job (e.g. the allocation runs out). Every step is appended to the
``--output`` CSV immediately and logged as it happens, so a partial trajectory
is never lost if the run stops early.

To compare apples-to-apples with the simulator, the rollout mirrors the config
the genome was *evaluated* under -- its recorded eval seed, ``max_steps``,
``env_kwargs`` and greedy action selection -- and also rolls the identical
episode out on the exact local simulator so the two returns are directly
comparable. The only intended differences are the QPU's noise and finite shots
(the simulator is exact); everything else is matched.

Standalone probe, run with your own IBM credentials; dry run by default (add
``--submit`` to use the QPU). See ``run_on_ibm_hardware.py`` for the credential
setup.

Example::

    python -u scripts/rollout_on_ibm_hardware.py --genome_json <genome>.json \
        --name <account> --backend <backend> --submit
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

# MuJoCo needs an offscreen GL backend to render frames on a headless host;
# default to EGL unless the environment already chose one.
os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from loguru import logger  # noqa: E402

import run_on_ibm_hardware as probe  # noqa: E402 - reuse the probe's IBM helpers
from spot_check_on_ibm_hardware import quantum_inputs_for  # noqa: E402

from src.circuits.circuit import (  # noqa: E402
    CircuitGenome,
    QISKIT_CLASSICAL_REGISTER_NAME,
)
from src.examples.visualize_rl import resolve_environment, save_gif  # noqa: E402
from src.trainer.reinforcement_trainer import (  # noqa: E402
    RLEnvironment,
    select_action,
    to_env_action,
)
from src.utils.genome_archive import (  # noqa: E402
    add_genome_source_arguments,
    check_genome_source_arguments,
    load_genome_dict,
)


def greedy_env_action(
    genome: CircuitGenome, probabilities: np.ndarray, environment: RLEnvironment
) -> "object":
    """Decodes a probability vector into the greedy action for the environment.

    Passes the probabilities through the genome's decoder, then takes the greedy
    action -- the per-dimension mean for a continuous policy, or the argmax logit
    for a discrete one -- returned in the environment's native format via
    :func:`to_env_action`. This mirrors the greedy branch of :func:`select_action`
    so the hardware action is decoded exactly as the simulator one is, differing
    only in where the probabilities came from.

    Args:
        genome: The initialized genome (its decoder maps probs -> policy output).
        probabilities: A circuit output distribution.
        environment: The environment (action space and bounds).

    Returns:
        The action in the format ``env.step`` expects.
    """

    with torch.no_grad():
        probability_tensor = torch.tensor([probabilities], dtype=torch.float32)
        if genome.decoder is not None:
            output = genome.decoder(probability_tensor, None).squeeze(0)
        else:
            output = probability_tensor.squeeze(0)

    policy_part = output[: environment.n_policy_outputs]
    if environment.continuous:
        action_tensor = policy_part[: environment.n_actions]
    else:
        action_tensor = torch.tensor(int(policy_part.argmax()))
    return to_env_action(action_tensor, environment)


def quick_usage(job: "object") -> float | None:
    """Reads a job's QPU usage once, without retrying.

    The retrying reader is too slow to call every step; this takes a single
    best-effort reading, returning ``None`` if the value is not yet populated (in
    which case the caller falls back to the per-step estimate).

    Args:
        job: A completed runtime job.

    Returns:
        QPU seconds if available and positive, else ``None``.
    """

    try:
        usage = job.usage()
        if isinstance(usage, (int, float)) and usage > 0:
            return float(usage)
        if isinstance(usage, dict):
            for key in ("quantum_seconds", "seconds"):
                if usage.get(key):
                    return float(usage[key])
    except Exception:  # noqa: BLE001
        pass
    return None


def action_to_str(action: "object") -> str:
    """Serializes an action to a single CSV cell.

    A discrete action (int) or a continuous action (array) both become a
    space-separated string, so the trajectory can be replayed deterministically
    later (same env + seed + actions) to re-render it with no QPU cost.

    Args:
        action: The action taken (an int or a 1-D float array).

    Returns:
        The action as a space-separated string.
    """

    values = np.atleast_1d(np.asarray(action))
    return " ".join(f"{float(value):.6f}" for value in values)


def simulator_reference(
    genome: CircuitGenome,
    environment: RLEnvironment,
    seed: int,
    max_steps: int,
) -> tuple[float, int]:
    """Rolls the identical episode out on the exact local simulator.

    Uses the same greedy selection, seed and step cap as the hardware rollout, so
    its return is the apples-to-apples reference the hardware run is compared to.

    Args:
        genome: The initialized genome policy.
        environment: The :class:`RLEnvironment` to play in.
        seed: Environment reset seed (the genome's recorded eval seed).
        max_steps: Maximum steps to roll.

    Returns:
        A tuple ``(return, steps_taken)``.
    """

    import gymnasium as gym

    gym_env = gym.make(environment.env_id, **(environment.env_kwargs or {}))
    observation, _ = gym_env.reset(seed=seed)
    total_return = 0.0
    steps = 0
    for _ in range(max_steps):
        action = select_action(genome, environment, observation, stochastic=False)
        observation, reward, terminated, truncated, _ = gym_env.step(action)
        total_return += float(reward)
        steps += 1
        if terminated or truncated:
            break
    gym_env.close()
    return total_return, steps


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the hardware rollout.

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
        "--backend", default=None, help="Backend (default: least busy)."
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum steps (default: the genome's recorded eval max_steps).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Env reset seed (default: the genome's recorded eval seed, to match "
        "the simulator evaluation).",
    )
    parser.add_argument(
        "--budget_seconds",
        type=float,
        default=0.0,
        help="Optional QPU-second cap for this run; 0 (default) means no cap -- "
        "run until the episode ends, max_steps, or the device refuses a job.",
    )
    parser.add_argument(
        "--est_qpu_seconds_per_step",
        type=float,
        default=3.0,
        help="Per-step QPU estimate, used only for the running tally / optional cap.",
    )
    parser.add_argument("--shots", type=int, default=4096, help="Shots per step.")
    parser.add_argument(
        "--optimization_level", type=int, default=1, choices=[0, 1, 2, 3]
    )
    parser.add_argument(
        "--target",
        choices=["pennylane", "qiskit"],
        default=None,
        help="Backend for --simulate (default: the genome's own target). Ignored "
        "for a hardware run, which always uses qiskit.",
    )
    parser.add_argument("--env", default=None, help="Override the environment name.")
    parser.add_argument(
        "--output",
        default="outputs/hardware_rollout.csv",
        help="CSV path for the per-step trajectory (written incrementally).",
    )
    parser.add_argument(
        "--output_gif",
        default="outputs/hardware_rollout.gif",
        help="GIF path for the rendered hardware rollout (empty string to disable "
        "rendering). Rendering is local and uses no QPU time.",
    )
    parser.add_argument("--fps", type=int, default=30, help="GIF frame rate.")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually run on the QPU. Without it (and without --simulate), dry "
        "run (no QPU time).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run the identical rollout loop on the exact local simulator instead "
        "of the QPU (no quantum time). Exercises the full render/log pipeline and "
        "produces the noiseless reference animation.",
    )
    parser.add_argument("--logging_level", default="INFO")
    return parser


def main() -> None:
    """Runs the hardware rollout per the parsed arguments.

    Returns:
        None. Logs each step's reward and the running return/QPU tally, writes
        the trajectory to ``--output`` incrementally, and prints a final summary
        comparing the hardware return to the exact-simulator return for the same
        config.
    """

    parser = build_parser()
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)
    check_genome_source_arguments(parser, args)

    serialized = load_genome_dict(args.genome_json, args.archive, args.genome_number)
    genome = CircuitGenome.from_dict(serialized)

    # Choose the backend to run on. Hardware (and the hardware dry run) require
    # qiskit; --simulate can run on either backend (default: the genome's own, so
    # a PennyLane-evolved genome simulates on PennyLane unless --target says
    # otherwise).
    if args.simulate and not args.submit:
        run_target = args.target or genome.target
    else:
        run_target = "qiskit"
    if genome.target != run_target:
        logger.info(f"retargeting genome from '{genome.target}' to '{run_target}'")
        genome.retarget(run_target)
    genome.initialize_model()

    environment = resolve_environment(genome, args.env)
    hyperparameters = genome.hyperparameters or {}
    metadata = genome.metadata or {}

    # Match the simulator evaluation config unless overridden.
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else int(hyperparameters.get("max_steps", 1000))
    )
    seed = args.seed
    if seed is None:
        seed = hyperparameters.get("eval_seed")
    if seed is None:
        seed = metadata.get("evaluation_seed", 0)
    seed = int(seed)
    logger.info(
        f"config: backend={run_target}, seed={seed}, max_steps={max_steps}, "
        f"greedy=True, env_kwargs={environment.env_kwargs or {}}"
    )

    # Exact simulator reference for the identical episode (local, no QPU).
    sim_return, sim_steps = simulator_reference(genome, environment, seed, max_steps)
    logger.info(
        f"simulator reference ({run_target}, same config): return={sim_return:.1f} "
        f"over {sim_steps} steps"
    )

    # The IBM connection and the one-time transpile are only needed to touch the
    # QPU; a --simulate run skips them entirely (fully offline, no credentials).
    backend = None
    isa_weighted = None
    if not args.simulate:
        service = probe.connect(args)
        backend = probe.pick_backend(service, args.backend)
        logger.info(f"target backend: {backend.name} (shots={args.shots})")

        # Transpile ONCE: structure is fixed across steps; only inputs change.
        # Bind the constant trained weights now, leaving the input parameters
        # free to assign per step -- avoids re-transpiling every step.
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

        pass_manager = generate_preset_pass_manager(
            optimization_level=args.optimization_level,
            backend=backend,
            seed_transpiler=seed,
        )
        isa_template = pass_manager.run(genome.qiskit_circuit)
        weight_binding = {
            parameter: float(value)
            for parameter, value in zip(
                genome.weight_vector, genome.get_active_parameters_as_list()
            )
        }
        isa_weighted = isa_template.assign_parameters(weight_binding)
        logger.info(
            f"transpiled once: depth={isa_weighted.depth()}, "
            f"{isa_weighted.num_parameters} free input parameters remain"
        )

    import gymnasium as gym

    if not args.submit and not args.simulate:
        # Validate the per-step bind pipeline locally (no QPU): one bind.
        gym_env = gym.make(environment.env_id, **(environment.env_kwargs or {}))
        observation, _ = gym_env.reset(seed=seed)
        quantum_inputs = quantum_inputs_for(genome, environment, observation)
        bound = isa_weighted.assign_parameters(
            dict(zip(genome.qiskit_input_vector, quantum_inputs))
        )
        gym_env.close()
        logger.info(
            f"DRY RUN -- per-step pipeline OK (bound circuit has "
            f"{bound.num_parameters} free params). Re-run with --submit to roll "
            "out on hardware, or --simulate to roll out on the local simulator."
        )
        return

    # --- closed-loop rollout (hardware, or local simulator with --simulate) --
    from contextlib import nullcontext

    simulate = args.simulate
    if simulate:
        session_context = nullcontext()
        logger.info("running the rollout on the LOCAL SIMULATOR (no QPU time)")
    else:
        from qiskit_ibm_runtime import Session, SamplerV2

        session_context = Session(backend=backend)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output_file = open(args.output, "w", newline="")
    writer = csv.writer(output_file)
    writer.writerow(["step", "reward", "return", "qpu_seconds_est", "action"])
    output_file.flush()

    # Rendering is local (no QPU); capture frames to a GIF unless disabled.
    capture = bool(args.output_gif)
    render_mode = "rgb_array" if capture else None
    frames: list[np.ndarray] = []
    gym_env = gym.make(
        environment.env_id, render_mode=render_mode, **(environment.env_kwargs or {})
    )
    observation, _ = gym_env.reset(seed=seed)
    if capture:
        frames.append(np.asarray(gym_env.render()))
    episode_return = 0.0
    qpu_estimate = 0.0
    steps_taken = 0
    stop_reason = "reached max_steps"

    try:
        with session_context as session:
            sampler = None if simulate else SamplerV2(mode=session)
            where = "local simulator" if simulate else backend.name
            logger.info(f"starting rollout on {where} ...")

            for step in range(max_steps):
                if (
                    not simulate
                    and args.budget_seconds > 0
                    and qpu_estimate + args.est_qpu_seconds_per_step
                    > args.budget_seconds
                ):
                    stop_reason = "reached QPU budget cap"
                    break

                quantum_inputs = quantum_inputs_for(genome, environment, observation)

                if simulate:
                    with torch.no_grad():
                        probabilities = (
                            genome.hybrid_model.quantum_layer(
                                torch.tensor([quantum_inputs], dtype=torch.float32)
                            )
                            .squeeze(0)
                            .numpy()
                        )
                    measured = None
                else:
                    isa_step = isa_weighted.assign_parameters(
                        dict(zip(genome.qiskit_input_vector, quantum_inputs))
                    )
                    try:
                        job = sampler.run([isa_step], shots=args.shots)
                        result = job.result()
                    except Exception as error:  # noqa: BLE001 - device/alloc failure
                        stop_reason = f"device refused/failed at step {step}: {error}"
                        logger.warning(stop_reason)
                        break
                    counts = getattr(
                        result[0].data, QISKIT_CLASSICAL_REGISTER_NAME
                    ).get_counts()
                    probabilities = probe.counts_to_distribution(
                        counts, genome.n_quantum_outputs()
                    )
                    measured = quick_usage(job)

                action = greedy_env_action(genome, probabilities, environment)

                observation, reward, terminated, truncated, _ = gym_env.step(action)
                episode_return += float(reward)
                steps_taken += 1
                if capture:
                    frames.append(np.asarray(gym_env.render()))

                if not simulate:
                    qpu_estimate += (
                        measured
                        if measured is not None
                        else args.est_qpu_seconds_per_step
                    )

                writer.writerow(
                    [
                        step,
                        f"{float(reward):.4f}",
                        f"{episode_return:.4f}",
                        f"{qpu_estimate:.1f}",
                        action_to_str(action),
                    ]
                )
                output_file.flush()
                logger.info(
                    f"step {step:04d}: reward={float(reward):+.3f} "
                    f"return={episode_return:.1f} qpu~{qpu_estimate:.0f}s"
                )

                if terminated or truncated:
                    stop_reason = "episode ended"
                    break
    finally:
        output_file.close()
        if capture and frames:
            try:
                os.makedirs(os.path.dirname(args.output_gif) or ".", exist_ok=True)
                save_gif(frames, args.output_gif, fps=args.fps)
            except Exception as error:  # noqa: BLE001 - don't lose data on render fail
                logger.warning(f"could not save GIF: {error}")
        gym_env.close()

    run_label = "simulator" if args.simulate else "hardware"
    logger.info("=" * 60)
    logger.info(f"rollout finished: {stop_reason}")
    logger.info(
        f"  {run_label} ({run_target}) steps taken: {steps_taken} (of max {max_steps})"
    )
    logger.info(f"  {run_label} return:  {episode_return:.1f}")
    logger.info(f"  reference return:   {sim_return:.1f} (same seed/config, exact)")
    logger.info(
        f"  recorded eval_return_mean: "
        f"{(genome.fitness or {}).get('eval_return_mean')}"
    )
    if not args.simulate:
        logger.info(f"  estimated QPU used: ~{qpu_estimate:.0f}s")
    logger.info(f"  trajectory written to: {args.output}")
    if args.output_gif:
        logger.info(f"  rollout animation written to: {args.output_gif}")


if __name__ == "__main__":
    main()
