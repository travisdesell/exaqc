"""Closed-loop RL rollout of a genome on IBM Quantum hardware.

Runs the evolved policy in its environment with **every action chosen by a real
QPU**: each step binds the current observation into the circuit, runs it in a
Qiskit Runtime ``Session`` (so the QPU stays reserved between steps rather than
re-queuing), decodes the measured distribution into an action, and steps the
environment -- until the episode ends, ``--max_steps`` is reached, or the device
refuses a job (e.g. the allocation runs out), or ``--max_time`` minutes have
passed since the script started. Every step is appended to the ``--output`` CSV
immediately and logged as it happens, so a partial trajectory is never lost if
the run stops early.

Each CSV row also records the step's job ID and where its wall-clock time went
(preparing the inputs, submitting, waiting for the result, local work, and the
idle gap since the previous circuit). After a hardware run, each job's
server-side metrics (queue and execution time, quantum seconds) are fetched
once and written beside the CSV as ``<output>_jobs.csv``, unless
``--skip_job_metrics`` is given.

The environment is not rendered during the rollout, so rendering never delays
the next QPU job. Instead, the recorded actions are replayed from the same seed
afterwards to render the GIF, and the replay's rewards are checked against the
recorded ones. ``--replay_csv`` does the same for an existing trajectory CSV,
with no QPU, credentials or circuit evaluations.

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
import time
from datetime import datetime
from typing import Any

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

#: Columns of the per-step trajectory CSV. The first five are what earlier
#: versions wrote, so older CSVs still replay with ``--replay_csv``.
TRAJECTORY_COLUMNS: list[str] = [
    "step",
    "reward",
    "return",
    "qpu_seconds_est",
    "action",
    "job_id",
    "prepare_s",
    "submit_s",
    "result_wait_s",
    "local_s",
    "gap_s",
    "step_s",
]

#: Columns of the per-job server metrics CSV written after a hardware rollout.
JOB_METRICS_COLUMNS: list[str] = [
    "step",
    "job_id",
    "created",
    "running",
    "finished",
    "server_queue_s",
    "server_run_s",
    "quantum_seconds",
    "client_step_s",
]

#: Largest per-step reward difference a replay may show and still count as
#: reproducing the recorded run (the trajectory CSV stores rewards to 4 decimals).
REPLAY_REWARD_TOLERANCE: float = 1e-3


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


def seconds_left(deadline: float | None) -> float | None:
    """Returns the seconds remaining before a ``time.monotonic()`` deadline.

    Args:
        deadline: The deadline as a ``time.monotonic()`` value, or ``None`` when
            there is no time limit.

    Returns:
        The seconds left (never negative), or ``None`` when there is no limit.
    """

    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def deadline_passed(deadline: float | None) -> bool:
    """Reports whether a ``time.monotonic()`` deadline has been reached.

    Args:
        deadline: The deadline as a ``time.monotonic()`` value, or ``None`` when
            there is no time limit.

    Returns:
        ``True`` if there is a deadline and it has passed, else ``False``.
    """

    return deadline is not None and time.monotonic() >= deadline


def action_to_str(action: Any) -> str:
    """Serializes an action to a single CSV cell.

    A discrete action (int) or a continuous action (array) both become a
    space-separated string, so the trajectory can be replayed deterministically
    later (same env + seed + actions) to re-render it with no QPU cost. Values
    are written with nine significant digits, enough to reproduce a ``float32``
    action exactly: a rounded action would make a long replay drift from the
    recorded run.

    Args:
        action: The action taken (an int or a 1-D float array).

    Returns:
        The action as a space-separated string.
    """

    values = np.atleast_1d(np.asarray(action))
    return " ".join(f"{float(value):.9g}" for value in values)


def parse_action(text: str, environment: RLEnvironment) -> Any:
    """Parses an action cell written by :func:`action_to_str`.

    Args:
        text: The space-separated action cell from a trajectory CSV.
        environment: The environment, which decides whether the action is
            continuous or discrete.

    Returns:
        A ``float32`` array for a continuous environment, or an ``int`` for a
        discrete one, in the format ``env.step`` expects.

    Raises:
        ValueError: If ``text`` holds no values or a value that is not a number,
            or more than one value for a discrete environment.
    """

    values = [float(value) for value in text.split()]
    if not values:
        raise ValueError("empty action cell")
    if environment.continuous:
        return np.asarray(values, dtype=np.float32)
    if len(values) != 1:
        raise ValueError(f"a discrete action has one value, got {text!r}")
    return int(round(values[0]))


def read_trajectory_csv(
    path: str, environment: RLEnvironment
) -> tuple[list[Any], list[float]]:
    """Reads the actions and rewards from a rollout's trajectory CSV.

    Only the ``action`` and ``reward`` columns are read, so CSVs written before
    the timing columns existed can be replayed too.

    Args:
        path: The trajectory CSV written by a rollout.
        environment: The environment the rollout ran in.

    Returns:
        A tuple ``(actions, rewards)`` in step order.

    Raises:
        ValueError: If the CSV has no ``action`` or ``reward`` column, or an
            action cell cannot be parsed.
    """

    actions: list[Any] = []
    rewards: list[float] = []
    with open(path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = {"action", "reward"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing column(s): {sorted(missing)}")
        for row in reader:
            actions.append(parse_action(row["action"], environment))
            rewards.append(float(row["reward"]))
    return actions, rewards


def replay_actions(
    environment: RLEnvironment, seed: int, actions: list[Any], render: bool
) -> tuple[list[np.ndarray], list[float]]:
    """Replays recorded actions in a new environment, optionally rendering it.

    Resetting with the same seed and taking the same actions reproduces the
    recorded episode without running the circuit, so the animation can be
    rendered after the rollout instead of slowing down every step of it.

    Args:
        environment: The :class:`RLEnvironment` to replay in.
        seed: The reset seed the recorded rollout used.
        actions: The actions taken, in the format ``env.step`` expects.
        render: Whether to capture an ``rgb_array`` frame after the reset and
            after each step.

    Returns:
        A tuple ``(frames, rewards)``: the captured frames (empty when ``render``
        is false) and each replayed step's reward. The replay stops early if the
        episode ends before ``actions`` runs out.
    """

    import gymnasium as gym

    gym_env = gym.make(
        environment.env_id,
        render_mode="rgb_array" if render else None,
        **(environment.env_kwargs or {}),
    )
    frames: list[np.ndarray] = []
    rewards: list[float] = []
    try:
        gym_env.reset(seed=seed)
        if render:
            frames.append(np.asarray(gym_env.render()))
        for action in actions:
            _, reward, terminated, truncated, _ = gym_env.step(action)
            rewards.append(float(reward))
            if render:
                frames.append(np.asarray(gym_env.render()))
            if terminated or truncated:
                break
    finally:
        gym_env.close()
    return frames, rewards


def first_reward_divergence(
    recorded: list[float],
    replayed: list[float],
    tolerance: float = REPLAY_REWARD_TOLERANCE,
) -> int | None:
    """Finds the first step where a replay stops matching the recorded rewards.

    Args:
        recorded: The rewards recorded during the rollout.
        replayed: The rewards the replay produced.
        tolerance: The largest absolute difference that still counts as a match.

    Returns:
        The index of the first step whose rewards differ by more than
        ``tolerance``, or where one sequence ends before the other; ``None`` if
        the two match throughout.
    """

    for index, (recorded_reward, replayed_reward) in enumerate(zip(recorded, replayed)):
        if abs(recorded_reward - replayed_reward) > tolerance:
            return index
    if len(recorded) != len(replayed):
        return min(len(recorded), len(replayed))
    return None


def render_replay(
    environment: RLEnvironment,
    seed: int,
    actions: list[Any],
    recorded_rewards: list[float],
    output_gif: str,
    fps: int,
) -> None:
    """Renders a recorded rollout to a GIF by replaying its actions.

    Warns if the replay's rewards diverge from the recorded ones (for example a
    different seed, or an older CSV whose rounded actions drift over a long
    episode), since from that step on the animation no longer shows the
    recorded run.

    Args:
        environment: The :class:`RLEnvironment` the rollout ran in.
        seed: The reset seed the rollout used.
        actions: The actions taken, in the format ``env.step`` expects.
        recorded_rewards: The reward recorded for each action.
        output_gif: Destination ``.gif`` path.
        fps: GIF frame rate.

    Returns:
        None. Writes the GIF to ``output_gif`` and logs whether the replay
        reproduced the recorded rewards.
    """

    started = time.perf_counter()
    frames, replayed = replay_actions(environment, seed, actions, render=True)
    divergence = first_reward_divergence(recorded_rewards, replayed)
    if divergence is None:
        logger.info(f"replay reproduced all {len(replayed)} recorded rewards")
    else:
        logger.warning(
            f"replay diverges from the recorded rewards at step {divergence}; the "
            "GIF does not show the recorded run from there on (check --seed)"
        )
    os.makedirs(os.path.dirname(output_gif) or ".", exist_ok=True)
    save_gif(frames, output_gif, fps=fps)
    logger.info(f"rendered the replay in {time.perf_counter() - started:.1f}s")


def jobs_csv_path(output: str) -> str:
    """Returns the per-job metrics CSV path for a trajectory CSV path.

    Args:
        output: The trajectory CSV path (``--output``).

    Returns:
        ``output`` with ``_jobs`` inserted before its extension, e.g.
        ``outputs/hardware_rollout_jobs.csv``.
    """

    root, extension = os.path.splitext(output)
    return f"{root}_jobs{extension or '.csv'}"


def timestamp_seconds(value: Any) -> float | None:
    """Converts an ISO-8601 timestamp from a job's metrics to POSIX seconds.

    Args:
        value: The timestamp string, or ``None`` if the server gave none.

    Returns:
        Seconds since the epoch, or ``None`` if ``value`` is missing or cannot
        be parsed.
    """

    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def interval(start: float | None, end: float | None) -> float | None:
    """Returns the seconds between two optional times.

    Args:
        start: The start time in seconds, or ``None``.
        end: The end time in seconds, or ``None``.

    Returns:
        ``end - start``, or ``None`` if either is missing.
    """

    if start is None or end is None:
        return None
    return end - start


def format_seconds(value: float | None) -> str:
    """Formats an optional duration for a CSV cell.

    Args:
        value: Seconds, or ``None``.

    Returns:
        The value to three decimals, or an empty string for ``None``.
    """

    return "" if value is None else f"{value:.3f}"


def mean_or_none(values: list[float]) -> float | None:
    """Returns the mean of a list, or ``None`` for an empty one.

    Args:
        values: The values to average.

    Returns:
        Their mean, or ``None`` if ``values`` is empty.
    """

    return sum(values) / len(values) if values else None


def log_session_details(session: Any, when: str) -> None:
    """Logs a Runtime session's state, limits and usage so far.

    Diagnostic only: a failure to read the details is logged, never raised.

    Args:
        session: The open :class:`qiskit_ibm_runtime.Session`.
        when: Label for the log line, e.g. ``"start"`` or ``"end"``.

    Returns:
        None. Logs the session's ID, state, interactive and maximum timeouts,
        and the usage time it has been charged.
    """

    try:
        details = session.details() or {}
    except Exception as error:  # noqa: BLE001 - diagnostics must not stop a run
        logger.warning(f"could not read session details ({when}): {error}")
        return
    logger.info(
        f"session {details.get('id') or session.session_id} ({when}): "
        f"state={details.get('state')}, mode={details.get('mode')}, "
        f"interactive_timeout={details.get('interactive_timeout')}s, "
        f"max_time={details.get('max_time')}s, "
        f"usage_time={details.get('usage_time')}s"
    )


def write_job_metrics(jobs: list[tuple[int, Any, float]], path: str) -> None:
    """Fetches each hardware job's server-side metrics and writes them to a CSV.

    Runs once after the rollout, so these API requests do not fall inside the
    timed steps. Each row holds the server's created, running and finished
    timestamps, the time the job spent queued (``running - created``) and
    executing (``finished - running``), the quantum seconds the job reports,
    and the step time measured by the client. The logged summary also gives the
    average client overhead: the client's step time minus the server's
    created-to-finished span (upload, result download and local work).

    Args:
        jobs: ``(step, job, client_step_seconds)`` for each submitted job, in
            step order.
        path: Destination CSV path.

    Returns:
        None. Writes ``path`` and logs a summary. A job whose metrics cannot be
        fetched gets empty cells and a warning.
    """

    logger.info(f"fetching server metrics for {len(jobs)} job(s) ...")
    queue_times: list[float] = []
    run_times: list[float] = []
    overheads: list[float] = []
    quantum_total = 0.0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(JOB_METRICS_COLUMNS)
        for index, (step, job, client_step) in enumerate(jobs):
            try:
                metrics = job.metrics() or {}
            except Exception as error:  # noqa: BLE001 - keep the other jobs' rows
                logger.warning(
                    f"could not fetch metrics for job {job.job_id()}: {error}"
                )
                metrics = {}
            timestamps = metrics.get("timestamps") or {}
            created = timestamp_seconds(timestamps.get("created"))
            running = timestamp_seconds(timestamps.get("running"))
            finished = timestamp_seconds(timestamps.get("finished"))
            queue_time = interval(created, running)
            run_time = interval(running, finished)
            server_span = interval(created, finished)
            quantum = (metrics.get("usage") or {}).get("quantum_seconds")
            if queue_time is not None:
                queue_times.append(queue_time)
            if run_time is not None:
                run_times.append(run_time)
            if server_span is not None:
                overheads.append(client_step - server_span)
            if quantum is not None:
                quantum_total += float(quantum)
            writer.writerow(
                [
                    step,
                    job.job_id(),
                    timestamps.get("created") or "",
                    timestamps.get("running") or "",
                    timestamps.get("finished") or "",
                    format_seconds(queue_time),
                    format_seconds(run_time),
                    "" if quantum is None else f"{float(quantum):.3f}",
                    f"{client_step:.3f}",
                ]
            )
            csv_file.flush()
            if (index + 1) % 50 == 0:
                logger.info(f"  fetched {index + 1}/{len(jobs)}")

    logger.info(f"job metrics written to: {path}")
    logger.info(
        f"  mean per job: server queue={format_seconds(mean_or_none(queue_times))}s, "
        f"server run={format_seconds(mean_or_none(run_times))}s, "
        f"client overhead={format_seconds(mean_or_none(overheads))}s"
    )
    logger.info(f"  total quantum seconds reported: {quantum_total:.1f}")


def simulator_reference(
    genome: CircuitGenome,
    environment: RLEnvironment,
    seed: int,
    max_steps: int,
    deadline: float | None = None,
) -> tuple[float, int]:
    """Rolls the identical episode out on the exact local simulator.

    Uses the same greedy selection, seed and step cap as the hardware rollout, so
    its return is the apples-to-apples reference the hardware run is compared to.

    Args:
        genome: The initialized genome policy.
        environment: The :class:`RLEnvironment` to play in.
        seed: Environment reset seed (the genome's recorded eval seed).
        max_steps: Maximum steps to roll.
        deadline: A ``time.monotonic()`` time at which to stop early (the
            ``--max_time`` limit), or ``None`` for no limit.

    Returns:
        A tuple ``(return, steps_taken)``; a reference stopped by ``deadline``
        covers only the steps taken.
    """

    import gymnasium as gym

    gym_env = gym.make(environment.env_id, **(environment.env_kwargs or {}))
    observation, _ = gym_env.reset(seed=seed)
    total_return = 0.0
    steps = 0
    for _ in range(max_steps):
        if deadline_passed(deadline):
            logger.warning(
                f"--max_time reached during the simulator reference after {steps} steps"
            )
            break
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
    parser.add_argument(
        "--max_time",
        type=float,
        default=5.0,
        help="Wall-clock limit in minutes, counted from when the script starts "
        "(default: 5). The simulator reference and the rollout stop once it is "
        "reached, and a job still waiting for its result is cancelled. The GIF "
        "and job metrics are still written afterwards. 0 means no limit.",
    )
    parser.add_argument(
        "--skip_job_metrics",
        action="store_true",
        help="Do not fetch each hardware job's server-side metrics after the "
        "rollout (one API request per job) into <output>_jobs.csv.",
    )
    parser.add_argument(
        "--replay_csv",
        default=None,
        help="Render --output_gif from an existing trajectory CSV by replaying its "
        "actions from the same seed, then exit. Needs no QPU, credentials or "
        "circuit evaluations; pass the same --seed the rollout used, if any.",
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
        "rendering). It is rendered after the rollout by replaying the recorded "
        "actions locally, so it uses no QPU time and does not slow the steps.",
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
        "of the QPU (no quantum time). Exercises the full render/log/timing "
        "pipeline and produces the noiseless reference animation.",
    )
    parser.add_argument("--logging_level", default="INFO")
    return parser


def main() -> None:
    """Runs the hardware rollout per the parsed arguments.

    Returns:
        None. Logs each step's reward, timing and the running return/QPU tally,
        writes the trajectory to ``--output`` incrementally, renders the GIF by
        replay, writes the per-job metrics CSV after a hardware run, and prints a
        final summary comparing the hardware return to the exact-simulator return
        for the same config. With ``--replay_csv`` it only renders that CSV's
        rollout to ``--output_gif``.
    """

    start_time = time.monotonic()
    parser = build_parser()
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)
    check_genome_source_arguments(parser, args)
    if args.max_time < 0:
        parser.error("--max_time must be 0 (no limit) or a positive number of minutes")
    if args.replay_csv and not args.output_gif:
        parser.error("--replay_csv renders to --output_gif, which must not be empty")
    deadline = start_time + args.max_time * 60.0 if args.max_time > 0 else None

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

    if args.replay_csv:
        # Re-render an existing rollout: no circuit, QPU or credentials needed.
        actions, recorded_rewards = read_trajectory_csv(args.replay_csv, environment)
        logger.info(f"replaying {len(actions)} recorded actions from {args.replay_csv}")
        render_replay(
            environment, seed, actions, recorded_rewards, args.output_gif, args.fps
        )
        return

    # Exact simulator reference for the identical episode (local, no QPU).
    sim_return, sim_steps = simulator_reference(
        genome, environment, seed, max_steps, deadline
    )
    logger.info(
        f"simulator reference ({run_target}, same config): return={sim_return:.1f} "
        f"over {sim_steps} steps"
    )
    if deadline_passed(deadline):
        logger.warning(
            f"--max_time ({args.max_time:g} min) reached before the rollout started; "
            "nothing was submitted"
        )
        return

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
        from qiskit_ibm_runtime.exceptions import RuntimeJobTimeoutError

        session_context = Session(backend=backend)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output_file = open(args.output, "w", newline="")
    writer = csv.writer(output_file)
    writer.writerow(TRAJECTORY_COLUMNS)
    output_file.flush()

    # The live environment is never rendered, so rendering cannot delay the next
    # QPU job; the GIF is rendered afterwards by replaying the recorded actions.
    gym_env = gym.make(environment.env_id, **(environment.env_kwargs or {}))
    observation, _ = gym_env.reset(seed=seed)
    actions: list[Any] = []
    rewards: list[float] = []
    jobs: list[tuple[int, Any, float]] = []
    step_times: list[float] = []
    wait_times: list[float] = []
    previous_circuit_end: float | None = None
    gif_written = False
    metrics_written = False
    episode_return = 0.0
    qpu_estimate = 0.0
    steps_taken = 0
    stop_reason = "reached max_steps"

    try:
        with session_context as session:
            sampler = None if simulate else SamplerV2(mode=session)
            where = "local simulator" if simulate else backend.name
            logger.info(f"starting rollout on {where} ...")
            if not simulate:
                log_session_details(session, "start")

            for step in range(max_steps):
                if deadline_passed(deadline):
                    stop_reason = f"reached --max_time ({args.max_time:g} min)"
                    break
                if (
                    not simulate
                    and args.budget_seconds > 0
                    and qpu_estimate + args.est_qpu_seconds_per_step
                    > args.budget_seconds
                ):
                    stop_reason = "reached QPU budget cap"
                    break

                step_start = time.perf_counter()
                quantum_inputs = quantum_inputs_for(genome, environment, observation)
                job_id = ""
                submit_seconds = 0.0

                if simulate:
                    prepare_seconds = time.perf_counter() - step_start
                    circuit_start = time.perf_counter()
                    with torch.no_grad():
                        probabilities = (
                            genome.hybrid_model.quantum_layer(
                                torch.tensor([quantum_inputs], dtype=torch.float32)
                            )
                            .squeeze(0)
                            .numpy()
                        )
                    circuit_end = time.perf_counter()
                    wait_seconds = circuit_end - circuit_start
                else:
                    isa_step = isa_weighted.assign_parameters(
                        dict(zip(genome.qiskit_input_vector, quantum_inputs))
                    )
                    prepare_seconds = time.perf_counter() - step_start
                    circuit_start = time.perf_counter()
                    job = None
                    try:
                        job = sampler.run([isa_step], shots=args.shots)
                        job_id = job.job_id()
                        submitted = time.perf_counter()
                        submit_seconds = submitted - circuit_start
                        result = job.result(timeout=seconds_left(deadline))
                    except RuntimeJobTimeoutError:
                        stop_reason = (
                            f"reached --max_time ({args.max_time:g} min) while "
                            f"waiting for job {job_id} at step {step}"
                        )
                        logger.warning(stop_reason)
                        try:
                            job.cancel()
                            logger.info(f"cancelled job {job_id}")
                        except Exception as error:  # noqa: BLE001 - may have finished
                            logger.warning(f"could not cancel job {job_id}: {error}")
                        break
                    except Exception as error:  # noqa: BLE001 - device/alloc failure
                        stop_reason = f"device refused/failed at step {step}: {error}"
                        logger.warning(stop_reason)
                        break
                    circuit_end = time.perf_counter()
                    wait_seconds = circuit_end - submitted
                    counts = getattr(
                        result[0].data, QISKIT_CLASSICAL_REGISTER_NAME
                    ).get_counts()
                    probabilities = probe.counts_to_distribution(
                        counts, genome.n_quantum_outputs()
                    )
                    qpu_estimate += args.est_qpu_seconds_per_step

                # Idle time between the previous circuit's result and this
                # circuit's submission: on hardware, the session sits idle for
                # this long, to compare against its interactive_timeout.
                gap_seconds = (
                    0.0
                    if previous_circuit_end is None
                    else circuit_start - previous_circuit_end
                )
                previous_circuit_end = circuit_end

                local_start = time.perf_counter()
                action = greedy_env_action(genome, probabilities, environment)
                observation, reward, terminated, truncated, _ = gym_env.step(action)
                local_seconds = time.perf_counter() - local_start
                step_seconds = time.perf_counter() - step_start

                episode_return += float(reward)
                steps_taken += 1
                actions.append(action)
                rewards.append(float(reward))
                step_times.append(step_seconds)
                wait_times.append(wait_seconds)
                if not simulate:
                    jobs.append((step, job, step_seconds))

                writer.writerow(
                    [
                        step,
                        f"{float(reward):.4f}",
                        f"{episode_return:.4f}",
                        f"{qpu_estimate:.1f}",
                        action_to_str(action),
                        job_id,
                        f"{prepare_seconds:.4f}",
                        f"{submit_seconds:.4f}",
                        f"{wait_seconds:.4f}",
                        f"{local_seconds:.4f}",
                        f"{gap_seconds:.4f}",
                        f"{step_seconds:.4f}",
                    ]
                )
                output_file.flush()
                logger.info(
                    f"step {step:04d}: reward={float(reward):+.3f} "
                    f"return={episode_return:.1f} wait={wait_seconds:.2f}s "
                    f"step={step_seconds:.2f}s qpu~{qpu_estimate:.0f}s"
                    + (f" job={job_id}" if job_id else "")
                )

                if terminated or truncated:
                    stop_reason = "episode ended"
                    break

            if not simulate:
                log_session_details(session, "end")
    finally:
        output_file.close()
        gym_env.close()
        if args.output_gif and actions:
            try:
                render_replay(
                    environment, seed, actions, rewards, args.output_gif, args.fps
                )
                gif_written = True
            except Exception as error:  # noqa: BLE001 - don't lose data on render fail
                logger.warning(f"could not save GIF: {error}")
        if jobs and not args.skip_job_metrics:
            try:
                write_job_metrics(jobs, jobs_csv_path(args.output))
                metrics_written = True
            except Exception as error:  # noqa: BLE001 - the trajectory is already saved
                logger.warning(f"could not write job metrics: {error}")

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
    if step_times:
        logger.info(
            f"  mean step time: {mean_or_none(step_times):.2f}s "
            f"(waiting for the circuit: {mean_or_none(wait_times):.2f}s); "
            f"total {sum(step_times) / 60.0:.1f} min"
        )
    logger.info(
        f"  elapsed since start: {(time.monotonic() - start_time) / 60.0:.1f} min"
    )
    if not args.simulate:
        logger.info(f"  estimated QPU used: ~{qpu_estimate:.0f}s")
    logger.info(f"  trajectory written to: {args.output}")
    if metrics_written:
        logger.info(f"  job metrics written to: {jobs_csv_path(args.output)}")
    if gif_written:
        logger.info(f"  rollout animation written to: {args.output_gif}")


if __name__ == "__main__":
    main()
