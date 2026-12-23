"""Summarize inheritance-study scores, diversity, and Adam-state transfer.

Reads one or more ``genomes.sqlar`` archives and reports the child's P/B/T/K
scores, retention shares, circuit and classical-tensor diversity, and, when
present, optimizer-state transfer coverage.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.evolution.policy_diagnostics import (
    circuit_fingerprint,
    classical_tensor_fingerprint,
    mean_actions,
    pairwise_mean_action_distance,
)
from src.objectives.reinforcement_learning_objective import make_environment
from src.utils.genome_archive import GenomeArchive, resolve_archive_path


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser for the inheritance analysis.

    Returns:
        The configured parser.
    """

    parser = argparse.ArgumentParser(
        description="Summarize P/B/T/K scores, diversity, and Adam-state transfer."
    )
    parser.add_argument(
        "--archives",
        nargs="+",
        required=True,
        help="Run directories or genomes.sqlar archives to summarize.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to write the summary.",
    )
    return parser


def _share(numerator: int, denominator: int) -> float | None:
    """Returns a share, or ``None`` when the denominator is zero.

    Args:
        numerator: Count of matching genomes.
        denominator: Count of genomes in the group.

    Returns:
        ``numerator / denominator``, or ``None``.
    """

    if denominator == 0:
        return None
    return numerator / denominator


def summarize_archive(archive_path: str) -> dict[str, Any]:
    """Summarizes one archive.

    Args:
        archive_path: A run directory or ``genomes.sqlar``.

    Returns:
        Score, retention, diversity, cost, and transfer summaries.
    """

    resolved = resolve_archive_path(archive_path)
    by_operator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fingerprints: set[tuple[Any, ...]] = set()
    classical: set[tuple[Any, ...]] = set()
    gate_counts: list[int] = []
    environment_steps = 0.0
    worker_seconds = 0.0
    transfer_by_operator: dict[str, dict[str, int]] = defaultdict(
        lambda: {"children": 0, "transferred_tensors": 0, "reset_tensors": 0}
    )
    reset_reasons: dict[str, int] = defaultdict(int)
    genomes: list[dict[str, Any]] = []

    with GenomeArchive.open_readonly(resolved) as reader:
        run_info = reader.run_info()
        for genome_number, serialized in reader.iter_genome_dicts():
            metadata = serialized.get("metadata") or {}
            genomes.append(serialized)
            operators = metadata.get("generated_by") or ["initial"]
            operator = operators[0] if operators else "initial"
            record = {
                "genome_number": genome_number,
                "P": metadata.get("parent_score"),
                "B": metadata.get("birth_score"),
                "T": metadata.get("last_score"),
                "K": metadata.get("selected_score"),
                "local_gain": metadata.get("local_gain"),
                "variation_change": metadata.get("variation_change"),
                "parent_change": metadata.get("parent_change"),
                "best_episode": metadata.get("best_episode"),
                "generated_by": operators,
            }
            by_operator[operator].append(record)
            fingerprints.add(circuit_fingerprint(serialized))
            classical.add(classical_tensor_fingerprint(serialized))
            gate_counts.append(
                sum(1 for gate in serialized.get("gates") or [] if gate.get("enabled", True))
            )
            environment_steps += float(metadata.get("environment_steps") or 0.0)
            worker_seconds += float(
                (metadata.get("timing") or {}).get("evaluation_seconds") or 0.0
            )
            transfer = metadata.get("optimizer_transfer") or {}
            if transfer:
                bucket = transfer_by_operator[operator]
                bucket["children"] += 1
                bucket["transferred_tensors"] += len(transfer.get("transferred") or [])
                resets = transfer.get("reset") or {}
                bucket["reset_tensors"] += len(resets)
                for reason in resets.values():
                    reset_reasons[str(reason)] += 1

    operator_summaries = {}
    for operator, records in by_operator.items():
        n = len(records)
        operator_summaries[operator] = {
            "n": n,
            "share_local_gain_above_1": _share(
                sum(
                    1
                    for record in records
                    if record["local_gain"] is not None and record["local_gain"] > 1.0
                ),
                n,
            ),
            "share_last_below_birth": _share(
                sum(
                    1
                    for record in records
                    if record["T"] is not None
                    and record["B"] is not None
                    and record["T"] < record["B"]
                ),
                n,
            ),
            "share_restored_birth": _share(
                sum(1 for record in records if record["best_episode"] == 0),
                n,
            ),
            "share_parent_gain_above_1": _share(
                sum(
                    1
                    for record in records
                    if record["parent_change"] is not None
                    and record["parent_change"] > 1.0
                ),
                n,
            ),
            "gate_addition_birth_beats_parent": sum(
                1
                for record in records
                if operator == "add_gate"
                and record["B"] is not None
                and record["P"] is not None
                and record["B"] > record["P"] + 1.0
            ),
            "gate_addition_crossed_during_training": sum(
                1
                for record in records
                if operator == "add_gate"
                and record["K"] is not None
                and record["P"] is not None
                and record["K"] > record["P"] + 1.0
                and not (
                    record["B"] is not None and record["B"] > record["P"] + 1.0
                )
            ),
        }

    diversity: dict[str, Any] = {
        "distinct_enabled_circuits": len(fingerprints),
        "mean_enabled_gates": (
            float(sum(gate_counts) / len(gate_counts)) if gate_counts else 0.0
        ),
        "distinct_classical_tensors": len(classical),
        "pairwise_mean_action_distance": None,
    }
    observations = run_info.get("frozen_observations")
    env_name = (run_info.get("arguments") or {}).get("env")
    if observations and env_name and genomes:
        try:
            environment = make_environment(env_name)
            action_sets = []
            for serialized in genomes[-20:]:
                genome = CircuitGenome.from_dict(serialized)
                genome.initialize_model()
                action_sets.append(mean_actions(genome, environment, observations))
            diversity["pairwise_mean_action_distance"] = pairwise_mean_action_distance(
                action_sets
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("Could not compute mean-action distances: {}", error)

    return {
        "archive": resolved,
        "inheritance": run_info.get("inheritance"),
        "n_genomes": len(genomes),
        "operators": operator_summaries,
        "diversity": diversity,
        "environment_steps": environment_steps,
        "worker_seconds": worker_seconds,
        "optimizer_transfer": {
            "by_operator": dict(transfer_by_operator),
            "reset_reasons": dict(reset_reasons),
        },
    }


def main() -> None:
    """Summarizes the requested archives.

    Returns:
        None. Logs the summary and optionally writes ``--output_json``.
    """

    parser = build_parser()
    args = parser.parse_args()
    summaries = [summarize_archive(path) for path in args.archives]
    payload = summaries[0] if len(summaries) == 1 else {"archives": summaries}
    logger.info("{}", json.dumps(payload, indent=2, default=str))
    if args.output_json is not None:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)


if __name__ == "__main__":
    main()
