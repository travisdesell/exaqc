"""Visualize a trained RL circuit genome acting in its target environment.

Loads a circuit genome produced by ``src.examples.reinforcement_learning`` --
from a JSON file (i.e. one written by ``CircuitGenome.to_dict``, such as one
downloaded from the dashboard), or from the run's ``genomes.sqlar`` archive by its genome
number -- rebuilds the quantum circuit, reconnects it to the Gymnasium
environment it was trained on, and rolls its policy so you can *watch* the
evolved circuit control the environment.

By default the rollout replays the action-selection regime the genome was
*scored* under, recovered from the genome itself (``--eval_policy match``).
That matters for a continuous environment, where the greedy action ignores the
policy's learned log-standard-deviation entirely: rolling a stochastically
scored genome greedily shows a policy that never produced its fitness. Pass
``--eval_policy greedy`` or ``--eval_policy stochastic`` to override.

The environment the genome was evolved for is recorded in the genome's
``task_target`` (e.g. ``"cartpole"``, the friendly ``--env`` name stamped by
:class:`~src.evolution.exaqc.EXAQC`), so it is auto-detected from the JSON;
``--env`` can override it. The genome's own ``encoder``/``decoder`` and gate
parameters are restored from the JSON, so the policy plays exactly as it was
evolved.

Two output modes:

* **Live** (default): renders an interactive window as the policy plays --
  ``python -m src.examples.visualize_rl --genome_json path/to/genome.json``.
* **Saved** (``--output_file PATH``): headless-friendly; writes an animated
  GIF of the rollout to ``PATH``.

Example::

    python -m src.examples.visualize_rl --genome_json genome_368.json --episodes 3
    python -m src.examples.visualize_rl --archive ./artifacts/cartpole --genome_number 368 --output_file rollout.gif
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

import gymnasium as gym
from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.objectives.reinforcement_learning_objective import (
    ENV_CHOICES,
    make_environment,
)
from src.trainer.reinforcement_trainer import (
    EVAL_POLICY_CHOICES,
    RLEnvironment,
    select_action,
)
from src.utils.genome_archive import (
    add_genome_source_arguments,
    check_genome_source_arguments,
    load_genome_dict,
)


def load_genome(
    json_path: str | None = None,
    archive: str | None = None,
    genome_number: int | None = None,
    target: str | None = None,
) -> CircuitGenome:
    """Loads and initializes a saved circuit genome.

    Give either ``json_path``, or ``archive`` together with ``genome_number``.
    ``learned_checkpoint`` loads the trained phenotype a Baldwinian run stored
    beside the heritable genome.

    Args:
        json_path: Path to a genome JSON produced by ``CircuitGenome.to_dict``.
        archive: A run's ``genomes.sqlar`` archive, or the run directory holding
            it.
        genome_number: The genome to load from ``archive``.
        target: Backend to rebuild the circuit on -- ``"qiskit"`` or
            ``"pennylane"``. ``None`` (the default) keeps the genome's own
            recorded target. Switching backends renames gate parameters but
            leaves the trained weights unchanged, so the rebuilt policy is
            numerically equivalent (see :meth:`CircuitGenome.retarget`); this is
            how a pennylane-evolved genome is run on the qiskit backend toward
            real hardware.

    Returns:
        The reconstructed :class:`CircuitGenome` with its ``hybrid_model``
        already initialized (ready for ``genome.forward``).

    Raises:
        ValueError: If the source is not given correctly, the archive holds no
            such genome (see :func:`~src.utils.genome_archive.load_genome_dict`),
            or ``target`` is not a known backend.
        OSError: If the file or archive cannot be read.
    """

    serialized = load_genome_dict(
        json_path, archive, genome_number, learned_checkpoint=learned_checkpoint
    )

    genome = CircuitGenome.from_dict(serialized)
    if target is not None and target != genome.target:
        logger.info(f"retargeting genome from '{genome.target}' to '{target}'")
        genome.retarget(target)
    genome.initialize_model()
    return genome


def resolve_environment(
    genome: CircuitGenome,
    env_name: str | None,
    *,
    map_name: str = "4x4",
    is_slippery: bool = False,
) -> RLEnvironment:
    """Rebuilds the :class:`RLEnvironment` the genome was evolved for.

    The environment name is taken from ``env_name`` when given, otherwise
    auto-detected from the genome's ``task_target`` -- the friendly ``--env``
    name that :class:`~src.evolution.exaqc.EXAQC` stamps onto every genome. The
    rebuilt environment is validated against the genome's encoder so a
    mismatched ``--env`` fails with a clear message rather than deep inside a
    forward pass.

    Args:
        genome: The loaded genome (used for auto-detection and validation).
        env_name: Friendly environment name (e.g. ``"cartpole"``), or ``None``
            to auto-detect from the genome's ``task_target``.
        map_name: FrozenLake map (``"4x4"`` or ``"8x8"``); ignored otherwise.
        is_slippery: FrozenLake slipperiness; ignored otherwise.

    Returns:
        A configured :class:`RLEnvironment`.

    Raises:
        ValueError: If the genome is not a reinforcement-learning genome, if the
            environment cannot be determined, or if the rebuilt environment's
            observation size does not match the genome encoder.
    """

    # Only reinforcement-learning genomes carry an environment to play in.
    if genome.task is not None and genome.task != "reinforcement_learning":
        raise ValueError(
            f"visualize_rl only handles reinforcement-learning genomes, but this "
            f"genome records task={genome.task!r}."
        )

    if env_name is None:
        # EXAQC stamps the friendly --env name onto every genome as its
        # task_target, so the environment is recovered directly rather than
        # reverse-mapped from a recorded Gymnasium id.
        env_name = genome.task_target
        if env_name is None:
            raise ValueError(
                "Could not determine the environment: the genome records no "
                "task_target. Pass --env explicitly."
            )
        if env_name not in ENV_CHOICES:
            raise ValueError(
                f"Genome records task_target={env_name!r}, which is not a known "
                f"--env (known: {sorted(ENV_CHOICES)}). Pass --env explicitly."
            )
        logger.info(
            f"auto-detected environment '{env_name}' from the genome's task_target"
        )

    # A genome evolved under modified rewards has to be replayed under them
    # too, or the returns reported here describe a different task than its
    # recorded fitness does.
    environment = make_environment(
        env_name,
        env_kwargs=(getattr(genome, "hyperparameters", {}) or {}).get("env_kwargs")
        or None,
        map_name=map_name,
        is_slippery=is_slippery,
    )

    # The genome's encoder expects exactly this many observation features; a
    # mismatch means the wrong environment was selected.
    expected = genome.encoder.n_inputs
    if environment.n_observation_features != expected:
        raise ValueError(
            f"Environment '{env_name}' produces "
            f"{environment.n_observation_features} observation features, but "
            f"the genome's encoder expects {expected}. This genome was likely "
            "trained on a different environment/configuration."
        )

    if genome.task_target is not None and genome.task_target != env_name:
        logger.warning(
            f"selected environment '{env_name}' differs from the genome's "
            f"recorded task_target '{genome.task_target}'."
        )

    return environment


def play_episode(
    genome: CircuitGenome,
    environment: RLEnvironment,
    gym_env: gym.Env,
    *,
    seed: int,
    max_steps: int,
    collect_frames: bool,
    stochastic: bool,
) -> tuple[float, list[np.ndarray]]:
    """Plays one episode, optionally collecting rendered frames.

    Args:
        genome: The initialized genome policy.
        environment: The :class:`RLEnvironment` (encoding/action metadata).
        gym_env: The Gymnasium environment to reset and step through.
        seed: Seed for ``gym_env.reset``.
        max_steps: Maximum number of steps to take.
        collect_frames: If True, append ``gym_env.render()`` frames (requires
            the env to have been created with ``render_mode="rgb_array"``).
        stochastic: If True, sample actions from the policy; otherwise take
            the greedy action. This must match the regime the genome was
            scored under, or the rollout shown is not the rollout evaluated.

    Returns:
        A tuple ``(episode_return, frames)``; ``frames`` is empty unless
        ``collect_frames`` is True.
    """

    observation, _ = gym_env.reset(seed=seed)
    frames: list[np.ndarray] = []
    episode_return = 0.0

    for _ in range(max_steps):
        if collect_frames:
            frames.append(np.asarray(gym_env.render()))

        # select_action returns the action already in the env's native format:
        # an int for discrete spaces, a clipped float array for continuous ones.
        action = select_action(genome, environment, observation, stochastic=stochastic)
        observation, reward, terminated, truncated, _ = gym_env.step(action)
        episode_return += float(reward)

        if terminated or truncated:
            break

    if collect_frames:
        frames.append(np.asarray(gym_env.render()))

    return episode_return, frames


def visualize(
    genome: CircuitGenome,
    environment: RLEnvironment,
    *,
    episodes: int,
    max_steps: int,
    seed: int,
    render_mode: str,
    stochastic: bool,
) -> tuple[list[float], list[np.ndarray]]:
    """Rolls the policy for several episodes, rendering each one.

    Args:
        genome: The initialized genome policy.
        environment: The :class:`RLEnvironment` to play in.
        episodes: Number of episodes to run.
        max_steps: Maximum steps per episode.
        seed: Base seed; episode ``i`` uses ``seed + i``.
        render_mode: ``"human"`` for a live window, or ``"rgb_array"`` to
            collect frames for saving.
        stochastic: If True, sample actions from the policy rather than taking
            the greedy action.

    Returns:
        A tuple ``(returns, frames)`` where ``returns`` holds each episode's
        total reward and ``frames`` holds the concatenated rendered frames
        (empty for ``render_mode="human"``).
    """

    collect_frames = render_mode == "rgb_array"
    returns: list[float] = []
    frames: list[np.ndarray] = []

    for episode in range(episodes):
        gym_env = gym.make(
            environment.env_id,
            render_mode=render_mode,
            **(environment.env_kwargs or {}),
        )
        episode_return, episode_frames = play_episode(
            genome,
            environment,
            gym_env,
            seed=seed + episode,
            max_steps=max_steps,
            collect_frames=collect_frames,
            stochastic=stochastic,
        )
        gym_env.close()

        returns.append(episode_return)
        frames.extend(episode_frames)
        logger.info(f"episode {episode:02d}: return={episode_return:.1f}")

    return returns, frames


def save_gif(frames: list[np.ndarray], path: str, fps: int) -> None:
    """Writes rendered frames to an animated GIF.

    Args:
        frames: RGB frames of shape ``(H, W, 3)`` (uint8).
        path: Destination ``.gif`` path.
        fps: Frames per second for playback.
    """

    from PIL import Image

    images = [Image.fromarray(frame.astype(np.uint8)) for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / max(1, fps)),
        loop=0,
    )
    logger.info(f"saved rollout animation ({len(frames)} frames) to {path}")


def resolve_eval_policy(genome: CircuitGenome, requested: str) -> str:
    """Decides which action-selection regime to replay a genome under.

    A rollout shown under a different regime than the genome was scored under
    is not the rollout that produced its fitness -- for a continuous
    environment the greedy action ignores the policy's learned
    log-standard-deviation entirely. ``"match"`` therefore recovers the regime
    from the genome itself.

    Args:
        genome: The loaded genome. Its ``metadata`` records the regime its
            fitness was actually measured under; its ``hyperparameters`` record
            what was requested (which may be ``"both"``).
        requested: The ``--eval_policy`` value; ``"match"`` to recover the
            genome's own regime, or an explicit ``"greedy"``/``"stochastic"``.

    Returns:
        ``"greedy"`` or ``"stochastic"``. A genome that requested ``"both"``
        replays greedily, the regime that drove its fitness; one that
        recorded no regime at all also replays greedily, with a warning.
    """

    if requested != "match":
        return requested

    # metadata carries the regime the recorded fitness was measured under,
    # which is exact; hyperparameters carry what was asked for, where "both"
    # means the greedy regime drove fitness.
    metadata = getattr(genome, "metadata", {}) or {}
    hyperparameters = getattr(genome, "hyperparameters", {}) or {}
    recorded = metadata.get("eval_policy") or hyperparameters.get("eval_policy")
    if recorded in ("greedy", "stochastic"):
        return recorded
    if recorded == "both":
        return "greedy"

    logger.warning(
        "genome records no eval_policy; rolling out greedily, which may not be "
        "the policy it was scored under."
    )
    return "greedy"


def main() -> None:
    """Parses arguments, loads the genome, and visualizes it in its env.

    Returns:
        None. Plays the rollout in a live window, or saves it as a GIF when
        ``--output_file`` is given.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    # --genome_json or --archive (with --genome_number) chooses the genome.
    add_genome_source_arguments(
        parser,
        json_help="Path to a genome JSON produced by the RL example script.",
    )
    parser.add_argument(
        "--env",
        choices=sorted(ENV_CHOICES),
        default=None,
        help="Environment to evaluate in (default: auto-detected from the genome).",
    )
    parser.add_argument(
        "--target",
        choices=["pennylane", "qiskit"],
        default=None,
        help="Quantum backend to rebuild the circuit on (default: the genome's "
        "own recorded target). Switching renames gate parameters but keeps the "
        "trained weights, so the policy is numerically equivalent; use "
        "'qiskit' to run a pennylane-evolved genome on the qiskit backend.",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Episodes to play.")
    parser.add_argument(
        "--eval_policy",
        choices=[
            "match",
            *(choice for choice in EVAL_POLICY_CHOICES if choice != "both"),
        ],
        default="match",
        help=(
            "Action-selection regime to roll out under. 'match' (the default) "
            "replays the regime the genome was scored under, read back from "
            "the genome itself; 'greedy' or 'stochastic' overrides it."
        ),
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Max steps per episode (default: from the genome, else 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base environment seed (default: a random seed).",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output GIF path. When given, saves the rollout to this file "
        "(headless); when omitted, renders a live window instead.",
    )
    parser.add_argument("--fps", type=int, default=30, help="GIF frames per second.")
    # FrozenLake options (used only when the environment is FrozenLake)
    parser.add_argument("--map_name", choices=["4x4", "8x8"], default="4x4")
    parser.add_argument("--is_slippery", action="store_true")
    parser.add_argument("--logging_level", type=str, default="INFO")

    args = parser.parse_args()
    check_genome_source_arguments(parser, args)

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)

    try:
        genome = load_genome(
            args.genome_json, args.archive, args.genome_number, target=args.target
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    logger.info(
        f"loaded genome {genome.genome_number} (target={genome.target}); "
        f"recorded fitness: {genome.fitness}"
    )

    environment = resolve_environment(
        genome,
        args.env,
        map_name=args.map_name,
        is_slippery=args.is_slippery,
    )

    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else int(genome.hyperparameters.get("max_steps", 500))
    )

    seed = args.seed if args.seed is not None else random.randrange(2**31)
    logger.info(f"using seed {seed}")

    eval_policy = resolve_eval_policy(genome, args.eval_policy)
    logger.info(f"rolling out under the {eval_policy!r} policy")

    render_mode = "rgb_array" if args.output_file is not None else "human"

    try:
        returns, frames = visualize(
            genome,
            environment,
            episodes=args.episodes,
            max_steps=max_steps,
            seed=seed,
            render_mode=render_mode,
            stochastic=eval_policy == "stochastic",
        )
    except Exception:
        if render_mode == "human":
            logger.error(
                "live rendering failed; on a headless machine pass "
                "--output_file PATH to save a GIF instead."
            )
        raise

    logger.info(
        f"evaluated {len(returns)} episodes on {environment.env_id}: "
        f"return_mean={np.mean(returns):.1f} return_std={np.std(returns):.1f} "
        f"(recorded eval_return_mean="
        f"{(genome.fitness or {}).get('eval_return_mean')})"
    )

    if args.output_file is not None and frames:
        directory = os.path.dirname(args.output_file)
        if directory:
            os.makedirs(directory, exist_ok=True)
        save_gif(frames, args.output_file, fps=args.fps)


if __name__ == "__main__":
    main()
