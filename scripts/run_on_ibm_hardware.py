"""Run a saved genome's quantum circuit once on IBM Quantum hardware.

A minimal smoke test to confirm an evolved circuit actually runs on a real
backend before wiring hardware into the training/rollout code. It:

1. loads a genome and rebuilds it on the qiskit backend (``CircuitGenome.retarget``),
2. binds one real input (an environment observation through the genome's encoder)
   and the trained gate weights, producing a concrete, parameter-free circuit,
3. transpiles that circuit for a chosen IBM backend,
4. (with ``--submit``) runs it once with ``SamplerV2`` and compares the measured
   probability distribution against the exact simulator distribution, while
   reporting the QPU time the run consumed and what that implies for a budget.

This is a standalone probe you run manually with your own IBM credentials -- it
is NOT an evolutionary entry point.

Safety: it does a **dry run by default** (everything except submitting to the
QPU, so it spends no quantum time). Add ``--submit`` to actually run on hardware.

Credentials (IBM Quantum Platform):
    The ``--token`` is an IBM Cloud **IAM API key** (https://cloud.ibm.com/iam/apikeys),
    NOT the instance CRN. The ``--instance`` is the CRN (``crn:v1:...``). Either
    pass both here, or save them once and omit them::

        python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; \
            S.save_account(channel='ibm_quantum_platform', token='<API_KEY>', \
            instance='<CRN>', name='<account>', set_as_default=True, overwrite=True)"

Examples::

    # 1. just check auth + list your backends (no QPU time):
    python scripts/run_on_ibm_hardware.py --genome_json <genome>.json --verify_only

    # 2. dry run: build + transpile for a backend, show the simulator result:
    python scripts/run_on_ibm_hardware.py --genome_json <genome>.json \
        --name <account> --backend <backend>

    # 3. actually run it once on hardware:
    python scripts/run_on_ibm_hardware.py --genome_json <genome>.json \
        --name <account> --backend <backend> --shots 4096 --submit
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# Make ``import src...`` work when run as ``python scripts/run_on_ibm_hardware.py``.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from loguru import logger  # noqa: E402

from src.circuits.circuit import (  # noqa: E402
    CircuitGenome,
    QISKIT_CLASSICAL_REGISTER_NAME,
)
from src.utils.genome_archive import (  # noqa: E402
    add_genome_source_arguments,
    check_genome_source_arguments,
    load_genome_dict,
)


def connect(args: argparse.Namespace) -> "object":
    """Builds a :class:`QiskitRuntimeService` from saved or passed credentials.

    Args:
        args: Parsed CLI arguments; uses ``token``/``instance``/``channel`` when
            given, otherwise falls back to a saved account (by ``name``, or the
            default account).

    Returns:
        A connected ``QiskitRuntimeService``.

    Raises:
        Exception: Whatever the runtime raises if authentication fails (bad key,
            wrong CRN, no saved account, ...).
    """

    from qiskit_ibm_runtime import QiskitRuntimeService

    if args.token and args.instance:
        logger.info("connecting with the token/instance passed on the command line")
        return QiskitRuntimeService(
            channel=args.channel, token=args.token, instance=args.instance
        )
    if args.name:
        logger.info(f"connecting with saved account {args.name!r}")
        return QiskitRuntimeService(name=args.name)
    logger.info("connecting with the default saved account")
    return QiskitRuntimeService()


def pick_backend(service: "object", backend_name: str | None) -> "object":
    """Selects the backend to target.

    Args:
        service: A connected ``QiskitRuntimeService``.
        backend_name: An explicit backend name, or ``None`` to pick the least
            busy operational, non-simulator device.

    Returns:
        A backend object.
    """

    if backend_name:
        return service.backend(backend_name)
    backend = service.least_busy(operational=True, simulator=False)
    logger.info(f"auto-selected least-busy backend: {backend.name}")
    return backend


def get_observation(genome: CircuitGenome, seed: int, synthetic: bool) -> np.ndarray:
    """Produces one input observation to bind into the circuit.

    By default resets the genome's recorded Gymnasium environment and returns its
    first observation (a real, representative input). Falls back to a seeded
    random vector if ``synthetic`` is set or the environment cannot be built
    (e.g. MuJoCo is not installed on this machine) -- fine for a smoke test,
    since the point is to exercise the hardware path, not to score the policy.

    Args:
        genome: The loaded genome (used for its encoder input size and env id).
        seed: Seed for the environment reset or the random vector.
        synthetic: If True, skip the environment and return a random vector.

    Returns:
        A 1-D ``float32`` array of length ``genome.encoder.n_inputs`` (or the
        circuit's quantum-input count if the genome has no encoder).
    """

    n_inputs = genome.encoder.n_inputs if genome.encoder else genome.n_quantum_inputs()

    if not synthetic:
        try:
            import gymnasium as gym

            env_id = (genome.fitness or {}).get("env_id") or genome.task_target
            environment = gym.make(env_id)
            observation, _ = environment.reset(seed=seed)
            environment.close()
            logger.info(f"using a reset observation from {env_id}")
            return np.asarray(observation, dtype=np.float32)
        except Exception as error:  # noqa: BLE001 - any env/MuJoCo issue -> fallback
            logger.warning(
                f"could not build the environment ({error}); falling back to a "
                "seeded synthetic observation."
            )

    rng = np.random.default_rng(seed)
    return rng.standard_normal(n_inputs).astype(np.float32)


def bind_circuit(
    genome: CircuitGenome, observation: np.ndarray
) -> tuple["object", list[float]]:
    """Binds one observation and the trained weights into the qiskit circuit.

    Args:
        genome: A genome already rebuilt on the qiskit backend
            (``initialize_model`` called), so ``qiskit_circuit``,
            ``qiskit_input_vector`` and ``weight_vector`` are populated.
        observation: The raw input observation.

    Returns:
        A tuple ``(bound_circuit, quantum_inputs)`` where ``bound_circuit`` has
        no free parameters and ``quantum_inputs`` is the encoder output fed to
        the circuit (also used to compute the simulator reference).
    """

    observation_tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        if genome.encoder is not None:
            quantum_inputs = genome.encoder(observation_tensor, None).squeeze(0)
        else:
            quantum_inputs = observation_tensor.squeeze(0)
    quantum_inputs = [float(value) for value in quantum_inputs.tolist()]

    weight_values = [float(value) for value in genome.get_active_parameters_as_list()]

    binding: dict["object", float] = {}
    for parameter, value in zip(genome.qiskit_input_vector, quantum_inputs):
        binding[parameter] = value
    for parameter, value in zip(genome.weight_vector, weight_values):
        binding[parameter] = value

    bound_circuit = genome.qiskit_circuit.assign_parameters(binding)
    return bound_circuit, quantum_inputs


def exact_probabilities(
    genome: CircuitGenome, quantum_inputs: list[float]
) -> np.ndarray:
    """Computes the exact (noiseless) output distribution on the local simulator.

    Reuses the genome's own qiskit quantum layer (a statevector ``SamplerQNN``),
    so the reference is indexed exactly like the hardware counts will be.

    Args:
        genome: The initialized qiskit genome.
        quantum_inputs: The encoder output (circuit input values).

    Returns:
        The length ``2**n_output_qubits`` probability vector.
    """

    with torch.no_grad():
        probabilities = genome.hybrid_model.quantum_layer(
            torch.tensor([quantum_inputs], dtype=torch.float32)
        )
    return probabilities.squeeze(0).numpy()


def counts_to_distribution(counts: dict[str, int], n_outcomes: int) -> np.ndarray:
    """Turns SamplerV2 bitstring counts into a normalized probability vector.

    Args:
        counts: Mapping from measured bitstring to its count.
        n_outcomes: Length of the output vector (``2**n_output_qubits``).

    Returns:
        A normalized length ``n_outcomes`` probability vector, indexed by the
        integer value of each bitstring (matching the simulator reference).
    """

    distribution = np.zeros(n_outcomes, dtype=np.float64)
    for bitstring, count in counts.items():
        distribution[int(bitstring, 2)] += count
    total = distribution.sum()
    return distribution / total if total else distribution


def read_usage_seconds(
    job: "object", retries: int = 6, delay: float = 2.0
) -> float | None:
    """Best-effort read of the QPU seconds a completed job consumed.

    IBM populates a job's usage a moment *after* its result is returned, so a
    read taken immediately can come back as 0/None; this retries a few times
    until a positive value appears. Different qiskit-ibm-runtime versions expose
    the value differently (``job.usage()`` as a number or dict, or
    ``job.metrics()['usage']``), so all the common shapes are tried each attempt.

    Args:
        job: The completed runtime job.
        retries: How many times to re-read before giving up.
        delay: Seconds to wait between reads.

    Returns:
        QPU usage in seconds, or ``None`` if it could not be determined.
    """

    def read_once() -> float | None:
        """Reads the usage once from either ``usage()`` or ``metrics()``."""
        try:
            usage = job.usage()
            if isinstance(usage, (int, float)):
                return float(usage)
            if isinstance(usage, dict):
                for key in ("quantum_seconds", "seconds", "usage"):
                    if key in usage:
                        return float(usage[key])
        except Exception:  # noqa: BLE001 - fall through to metrics()
            pass
        try:
            usage = job.metrics().get("usage", {})
            if isinstance(usage, dict):
                for key in ("quantum_seconds", "seconds"):
                    if key in usage:
                        return float(usage[key])
        except Exception:  # noqa: BLE001
            pass
        return None

    value: float | None = None
    for attempt in range(retries):
        value = read_once()
        if value and value > 0:
            return value
        if attempt < retries - 1:
            time.sleep(delay)
    return value


def report_comparison(hardware: np.ndarray, exact: np.ndarray, top: int = 8) -> None:
    """Prints a side-by-side of the hardware and simulator distributions.

    Args:
        hardware: The measured (hardware) probability vector.
        exact: The exact (simulator) probability vector.
        top: How many of the highest-probability outcomes to show.
    """

    n_bits = int(np.log2(len(exact)))
    total_variation = 0.5 * float(np.abs(hardware - exact).sum())
    order = np.argsort(exact)[::-1][:top]

    logger.info(
        f"total variation distance (hardware vs simulator): {total_variation:.4f}"
    )
    logger.info(
        f"argmax match: simulator={int(exact.argmax())}, hardware={int(hardware.argmax())}"
    )
    logger.info(f"top {top} outcomes (by simulator probability):")
    logger.info(f"  {'outcome':>10}  {'simulator':>10}  {'hardware':>10}")
    for index in order:
        bitstring = format(int(index), f"0{n_bits}b")
        logger.info(
            f"  {bitstring:>10}  {exact[index]:>10.4f}  {hardware[index]:>10.4f}"
        )


def report_budget(usage_seconds: float, budget_seconds: float) -> None:
    """Extrapolates one circuit's QPU usage against an allocation budget.

    Args:
        usage_seconds: QPU seconds consumed by the single circuit just run.
        budget_seconds: Total QPU-second allocation (e.g. 900 for 15 minutes).
    """

    logger.info(f"this run consumed ~{usage_seconds:.2f} QPU-seconds")
    if usage_seconds <= 0:
        logger.info("cannot extrapolate from a non-positive usage reading")
        return
    circuits_in_budget = budget_seconds / usage_seconds
    logger.info(
        f"at that rate, a {budget_seconds / 60:.0f}-minute budget buys "
        f"~{circuits_in_budget:.0f} circuit executions"
    )
    logger.info(
        "  (an RL rollout runs one circuit per environment step, sequentially, "
        f"so that is ~{circuits_in_budget:.0f} total steps across all episodes)"
    )


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the hardware smoke test.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    add_genome_source_arguments(
        parser, json_help="Path to a genome JSON to run on hardware."
    )
    # --- credentials -------------------------------------------------------
    parser.add_argument("--token", default=None, help="IBM Cloud IAM API key.")
    parser.add_argument("--instance", default=None, help="Instance CRN (crn:v1:...).")
    parser.add_argument(
        "--channel", default="ibm_quantum_platform", help="Runtime channel."
    )
    parser.add_argument(
        "--name", default=None, help="Named saved account to use (from save_account)."
    )
    # --- what to run -------------------------------------------------------
    parser.add_argument(
        "--backend",
        default=None,
        help="Backend name (default: auto-select the least busy real device).",
    )
    parser.add_argument("--shots", type=int, default=4096, help="Shots to run.")
    parser.add_argument(
        "--optimization_level",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="Transpiler optimization level.",
    )
    parser.add_argument(
        "--budget_seconds",
        type=float,
        default=900.0,
        help="QPU-second allocation to extrapolate against (900 = 15 minutes).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Observation/transpile seed."
    )
    parser.add_argument(
        "--synthetic_input",
        action="store_true",
        help="Use a seeded random observation instead of resetting the environment.",
    )
    # --- safety ------------------------------------------------------------
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Only connect and list backends; do not build or run anything.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually run on the QPU. Without this, does a dry run (no QPU time).",
    )
    parser.add_argument("--logging_level", default="INFO")
    return parser


def main() -> None:
    """Runs the smoke test end to end per the parsed arguments.

    Returns:
        None. Logs backend info, the transpiled circuit stats, and -- when
        ``--submit`` is given -- the hardware vs simulator comparison and the
        QPU usage.
    """

    parser = build_parser()
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)

    # --verify_only never touches the genome, so check the source lazily.
    if not args.verify_only:
        check_genome_source_arguments(parser, args)

    service = connect(args)

    if args.verify_only:
        logger.info("authentication OK; available backends:")
        for backend in service.backends():
            logger.info(f"  {backend.name}")
        try:
            logger.info(
                f"least busy: {service.least_busy(operational=True, simulator=False).name}"
            )
        except Exception as error:  # noqa: BLE001
            logger.warning(f"could not query least-busy backend: {error}")
        return

    # Load and rebuild the genome on the qiskit backend.
    serialized = load_genome_dict(args.genome_json, args.archive, args.genome_number)
    genome = CircuitGenome.from_dict(serialized)
    if genome.target != "qiskit":
        logger.info(f"retargeting genome from '{genome.target}' to 'qiskit'")
        genome.retarget("qiskit")
    genome.initialize_model()
    logger.info(
        f"loaded genome {genome.genome_number}: {len(genome.qubits)} qubits, "
        f"{len(genome.weight_vector)} trainable gate parameters, "
        f"{genome.n_quantum_outputs()} output probabilities"
    )

    backend = pick_backend(service, args.backend)
    logger.info(f"target backend: {backend.name}")

    observation = get_observation(genome, args.seed, args.synthetic_input)
    bound_circuit, quantum_inputs = bind_circuit(genome, observation)
    exact = exact_probabilities(genome, quantum_inputs)

    # Transpile for the real device (adds routing/SWAPs for its coupling map).
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pass_manager = generate_preset_pass_manager(
        optimization_level=args.optimization_level,
        backend=backend,
        seed_transpiler=args.seed,
    )
    isa_circuit = pass_manager.run(bound_circuit)

    two_qubit_gates = sum(
        count
        for name, count in isa_circuit.count_ops().items()
        if name in {"cz", "cx", "ecr"}
    )
    logger.info(
        f"transpiled circuit: depth={isa_circuit.depth()}, "
        f"2-qubit gates={two_qubit_gates}, total ops={sum(isa_circuit.count_ops().values())}"
    )
    logger.info(
        f"simulator argmax outcome: {int(exact.argmax())} (p={exact.max():.4f})"
    )

    if not args.submit:
        logger.info(
            "DRY RUN -- not submitting to the QPU (no quantum time used). "
            "Re-run with --submit to run this circuit on hardware."
        )
        return

    # --- actually run on hardware -----------------------------------------
    from qiskit_ibm_runtime import SamplerV2

    logger.info(f"submitting 1 circuit x {args.shots} shots to {backend.name} ...")
    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_circuit], shots=args.shots)
    logger.info(f"job id: {job.job_id()} -- waiting for result (this may queue) ...")
    result = job.result()

    data = result[0].data
    counts = getattr(data, QISKIT_CLASSICAL_REGISTER_NAME).get_counts()
    hardware = counts_to_distribution(counts, len(exact))

    report_comparison(hardware, exact)
    usage_seconds = read_usage_seconds(job)
    if usage_seconds is not None:
        report_budget(usage_seconds, args.budget_seconds)
    else:
        logger.warning(
            "could not read QPU usage from the job; check job.metrics() manually"
        )


if __name__ == "__main__":
    main()
