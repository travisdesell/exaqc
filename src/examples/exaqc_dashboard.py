"""A web dashboard for EXAQC runs -- genomes, ancestry, insertion rates and search progress.

Starts a local web server over runs' ``genomes.sqlar`` archives and serves a
dashboard for them. Give the runs as run output directories, or give a
directory to watch, where every run below it is shown -- including runs started
after the dashboard. Runs can be browsed while their searches are still running,
and a genome's architecture diagram and training plot are drawn on demand, so
the search itself never has to draw them::

    python3 -m src.examples.exaqc_dashboard --runs ./artifacts/iris
    python3 -m src.examples.exaqc_dashboard --directory ./2026_ppsn_exaqc/classification --groups iris seeds wine
    python3 -m src.examples.exaqc_dashboard --runs ./artifacts/iris_nsga2_speciation \\
        --objectives mean_class_accuracy:-1 n_parameters:1

Then open the printed address (http://127.0.0.1:8000/ by default). To look at
runs on a remote machine, start the dashboard there and forward its port, e.g.
``ssh -L 8000:localhost:8000 cluster``.
"""

from __future__ import annotations

import argparse
import sys

from loguru import logger

from src.utils.artifact_viewer.app import serve
from src.utils.artifact_viewer.server import MAX_OBJECTIVES, objective_specs


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser for the EXAQC dashboard.

    Returns:
        The configured :class:`argparse.ArgumentParser`.
    """

    parser = argparse.ArgumentParser(
        description="A dashboard for EXAQC runs -- their genomes, ancestry, insertion rates and search progress -- in a local web page."
    )

    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--runs",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Run output directories (or their genomes.sqlar files) to show. A run whose search has "
            "not written its archive yet (or not even created its directory) appears once it has."
        ),
    )
    sources.add_argument(
        "--directory",
        type=str,
        default=None,
        help=(
            "A directory to watch instead: every run below it, at any depth, is shown, including "
            "runs started while the dashboard is running."
        ),
    )

    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Substrings grouping runs for comparison: a run joins every group whose substring "
            "appears in its path (as with the analysis scripts' --groups)."
        ),
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help=(
            "Address to serve on. The default only accepts connections from this machine; view "
            "remote runs by forwarding the port over SSH."
        ),
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to serve on (0 picks a free port).",
    )

    parser.add_argument(
        "--open_browser",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Open the dashboard in a web browser once it is running.",
    )

    parser.add_argument(
        "--mcp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Serve the MCP interface at /mcp, so an agent can query the same runs over the "
            "same port as the dashboard."
        ),
    )

    parser.add_argument(
        "--allow_annotations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Let the dashboard and its MCP interface write notes and tags, kept in each run's "
            "annotations.sqlite beside its archive (the archive itself is never written). Anyone "
            "who can reach the dashboard's port can then write them."
        ),
    )

    parser.add_argument(
        "--objectives",
        type=str,
        nargs="+",
        default=None,
        metavar="NAME:SIGN",
        help=(
            "Objectives to rank every run by, each NAME:SIGN. SIGN is -1 to maximize or 1 to "
            "minimize. One objective keeps the usual single-value charts. Two to four objectives "
            f"rank with NSGA-II (at most {MAX_OBJECTIVES}). Omit this to use the objectives each "
            "run recorded."
        ),
    )

    parser.add_argument(
        "--logging_level",
        type=str,
        default="INFO",
        help="""One of the 5 default logging levels for showing on terminal. Pick DEBUG to show everything.""",
    )

    return parser


def _checked_objectives(
    parser: argparse.ArgumentParser, raw: list[str] | None
) -> list[str] | None:
    """Checks ``--objectives`` and returns the values to rank runs by.

    Args:
        parser: The parser, used to report a bad value and exit.
        raw: The ``NAME:SIGN`` strings from the command line, or ``None`` when
            the argument was omitted.

    Returns:
        The same strings when they are one to four unique ``NAME:SIGN``
        objectives, or ``None`` when the argument was omitted.

    Raises:
        SystemExit: If a value is missing, duplicated, or not ``NAME:SIGN``
            with sign ``-1`` or ``1``, or if more than four are given.
    """

    if raw is None:
        return None
    if not 1 <= len(raw) <= MAX_OBJECTIVES:
        parser.error(
            f"--objectives takes 1 to {MAX_OBJECTIVES} NAME:SIGN values, not {len(raw)}."
        )
    specs = objective_specs({"objectives": raw})
    if len(specs) != len(raw):
        parser.error(
            "--objectives values must be NAME:SIGN, with SIGN -1 to maximize or 1 to minimize."
        )
    names = [str(spec["name"]) for spec in specs]
    if len(set(names)) != len(names):
        parser.error("--objectives names must be unique.")
    return raw


def main() -> None:
    """Starts the EXAQC dashboard and serves it until interrupted.

    Returns:
        None.
    """

    parser = build_parser()
    args = parser.parse_args()
    objectives = _checked_objectives(parser, args.objectives)

    logger.remove()
    logger.add(sys.stdout, level=args.logging_level)

    try:
        serve(
            runs=args.runs,
            directory=args.directory,
            groups=args.groups,
            host=args.host,
            port=args.port,
            open_browser=args.open_browser,
            mcp=args.mcp,
            allow_annotations=args.allow_annotations,
            objectives=objectives,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
