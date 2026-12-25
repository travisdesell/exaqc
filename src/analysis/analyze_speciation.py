"""Command-line analysis for the EXAQC speciation study.

```
python3 -m src.analysis.analyze_speciation --archive ./run --budget 5000 \\
    --species_threshold 3.0 --circuit_distance both
```
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from src.analysis.speciation_study import HELD_OUT_RL_EPISODES, analyze_archive


def build_parser() -> argparse.ArgumentParser:
    """Builds the speciation-study analysis parser.

    Returns:
        The argument parser.
    """

    parser = argparse.ArgumentParser(
        description="Analyze one EXAQC speciation-study archive."
    )
    parser.add_argument(
        "--archive",
        required=True,
        help="A run's genomes.sqlar, or the run directory holding it.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=5000,
        help="Completed evaluations to analyze, in insertion order.",
    )
    parser.add_argument(
        "--species_threshold",
        type=float,
        default=3.0,
        help="Replay join threshold T.",
    )
    parser.add_argument(
        "--circuit_distance",
        choices=["structure", "weights", "both"],
        default="both",
        help="Replay compatibility mode.",
    )
    parser.add_argument(
        "--max_population_size",
        type=int,
        default=100,
        help="Replay population capacity P.",
    )
    parser.add_argument(
        "--max_species_size",
        type=int,
        default=10,
        help="Replay per-species cap S.",
    )
    parser.add_argument("--w_encoder", type=float, default=1.0 / 3.0)
    parser.add_argument("--w_circuit", type=float, default=1.0 / 3.0)
    parser.add_argument("--w_decoder", type=float, default=1.0 / 3.0)
    parser.add_argument(
        "--window_start",
        type=int,
        default=1001,
        help="First evaluation of the calibration window.",
    )
    parser.add_argument(
        "--window_end",
        type=int,
        default=1500,
        help="Last evaluation of the calibration window.",
    )
    parser.add_argument(
        "--agreement_mode",
        choices=["structure", "weights", "both"],
        default=None,
        help="Second replay mode for species agreement.",
    )
    parser.add_argument(
        "--agreement_threshold",
        type=float,
        default=None,
        help="Second replay threshold for species agreement.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Score the selected finalist on the held-out protocol.",
    )
    parser.add_argument("--data_dir", default="data")
    parser.add_argument(
        "--download_dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--rl_episodes",
        type=int,
        default=HELD_OUT_RL_EPISODES,
        help="Held-out RL episodes when --score is set.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the JSON report to this path. Default: stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Runs the speciation-study analysis CLI.

    Args:
        argv: Optional argument list. ``None`` reads ``sys.argv``.

    Returns:
        None. Prints or writes the JSON report.
    """

    args = build_parser().parse_args(argv)
    report: dict[str, Any] = analyze_archive(
        args.archive,
        budget=args.budget,
        species_threshold=args.species_threshold,
        circuit_distance=args.circuit_distance,
        max_population_size=args.max_population_size,
        max_species_size=args.max_species_size,
        w_encoder=args.w_encoder,
        w_circuit=args.w_circuit,
        w_decoder=args.w_decoder,
        window_start=args.window_start,
        window_end=args.window_end,
        agreement_mode=args.agreement_mode,
        agreement_threshold=args.agreement_threshold,
        score=args.score,
        data_dir=args.data_dir,
        download=args.download_dataset,
        rl_episodes=args.rl_episodes,
    )
    payload = json.dumps(report, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
    else:
        sys.stdout.write(payload)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
