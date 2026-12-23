"""Re-score stored RL checkpoints on a fresh evaluation-seed panel.

The search scores every genome on one selection panel. This tool loads the
birth, last, and selected checkpoints of one archived genome and evaluates them
on seeds that were not used for selection, so a local gain can be negative.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.objectives.reinforcement_learning_objective import (
    ReinforcementLearningObjective,
    build_trainer,
    make_environment,
)
from src.utils.genome_archive import (
    GenomeArchive,
    add_genome_source_arguments,
    check_genome_source_arguments,
    resolve_archive_path,
)


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser for re-scoring RL checkpoints.

    Returns:
        The configured parser.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Re-score a reinforcement-learning genome's birth, last, and "
            "selected checkpoints on a fresh evaluation-seed panel."
        )
    )
    add_genome_source_arguments(
        parser,
        json_help="Path to a genome JSON file. Archive sidecars need --archive.",
    )
    parser.add_argument(
        "--eval_seed",
        type=int,
        required=True,
        help="Base seed of the fresh evaluation panel.",
    )
    parser.add_argument(
        "--eval_episodes",
        type=int,
        default=100,
        help="Number of fresh episodes in the panel.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to write the re-score report.",
    )
    return parser


def _load_checkpoint_genome(serialized: dict[str, Any]) -> CircuitGenome:
    """Rebuilds and initializes a genome from a serialized checkpoint.

    Args:
        serialized: A ``CircuitGenome.to_dict`` payload.

    Returns:
        The initialized genome.
    """

    genome = CircuitGenome.from_dict(serialized)
    genome.initialize_model()
    return genome


def _score_genome(
    genome: CircuitGenome,
    objective: ReinforcementLearningObjective,
    eval_seed: int,
    eval_episodes: int,
) -> dict[str, Any]:
    """Evaluates one checkpoint on the fresh panel.

    Args:
        genome: The checkpoint to score.
        objective: The RL objective that owns the trainer and environment.
        eval_seed: Base seed of the fresh panel.
        eval_episodes: Number of episodes in the panel.

    Returns:
        The trainer's evaluation metrics.
    """

    genome.hyperparameters = dict(genome.hyperparameters or {})
    genome.hyperparameters["eval_seed"] = eval_seed
    genome.hyperparameters["eval_episodes"] = eval_episodes
    hp = objective.trainer.resolve_hyperparameters(genome)
    return objective.trainer.evaluate(genome, objective.environment, hp)


def rescore_archive_genome(
    archive_path: str,
    genome_number: int,
    eval_seed: int,
    eval_episodes: int,
) -> dict[str, Any]:
    """Re-scores one archived genome's stored checkpoints.

    Args:
        archive_path: A run directory or ``genomes.sqlar``.
        genome_number: The genome to re-score.
        eval_seed: Base seed of the fresh panel.
        eval_episodes: Number of episodes in the panel.

    Returns:
        A report with birth, last, and selected scores and the fresh-seed
        differences.

    Raises:
        KeyError: If the archive holds no such genome.
    """

    resolved = resolve_archive_path(archive_path)
    with GenomeArchive.open_readonly(resolved) as reader:
        heritable = reader.get_genome_dict(genome_number)
        birth = reader.get_birth_checkpoint(genome_number) or heritable
        last = reader.get_last_checkpoint(genome_number)
        learned = (
            reader.get_learned_checkpoint(genome_number)
            if reader.has_learned_checkpoint(genome_number)
            else None
        )
        selected = learned if learned is not None else heritable

    template = CircuitGenome.from_dict(heritable)
    env_name = template.task_target
    if env_name is None:
        raise ValueError("the genome does not record the environment it was evolved for")
    hyperparameters = template.hyperparameters or {}
    environment = make_environment(
        env_name,
        env_kwargs=hyperparameters.get("env_kwargs") or {},
    )
    trainer = build_trainer(str(hyperparameters.get("algo", "ppo")))
    objective = ReinforcementLearningObjective(environment, trainer)

    report: dict[str, Any] = {
        "genome_number": genome_number,
        "eval_seed": eval_seed,
        "eval_episodes": eval_episodes,
        "selection_scores": {
            "P": heritable.get("metadata", {}).get("parent_score"),
            "B": heritable.get("metadata", {}).get("birth_score"),
            "T": heritable.get("metadata", {}).get("last_score"),
            "K": heritable.get("metadata", {}).get("selected_score"),
        },
    }
    birth_metrics = _score_genome(
        _load_checkpoint_genome(birth), objective, eval_seed, eval_episodes
    )
    selected_metrics = _score_genome(
        _load_checkpoint_genome(selected), objective, eval_seed, eval_episodes
    )
    last_metrics = (
        None
        if last is None
        else _score_genome(
            _load_checkpoint_genome(last), objective, eval_seed, eval_episodes
        )
    )
    report["fresh_scores"] = {
        "B": birth_metrics["return_mean"],
        "T": None if last_metrics is None else last_metrics["return_mean"],
        "K": selected_metrics["return_mean"],
    }
    report["fresh_local_gain"] = (
        report["fresh_scores"]["K"] - report["fresh_scores"]["B"]
    )
    report["metrics"] = {
        "birth": birth_metrics,
        "last": last_metrics,
        "selected": selected_metrics,
    }
    return report


def main() -> None:
    """Re-scores one genome and logs or writes the report.

    Returns:
        None. Prints the report and optionally writes ``--output_json``.
    """

    parser = build_parser()
    args = parser.parse_args()
    check_genome_source_arguments(parser, args)
    if args.archive is None:
        parser.error("rescore_rl needs --archive and --genome_number.")

    report = rescore_archive_genome(
        args.archive, args.genome_number, args.eval_seed, args.eval_episodes
    )
    logger.info("{}", json.dumps(report, indent=2))
    if args.output_json is not None:
        directory = os.path.dirname(args.output_json)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
