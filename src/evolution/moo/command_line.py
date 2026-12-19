"""Command-line pieces shared by the multi-objective entry points.

``src.examples.classification_moo`` and
``src.examples.reinforcement_learning_moo`` run the same NSGA-II / NSGA-III
search over different tasks. What they share lives here: the population
sub-commands, the ``--objectives`` flag and its parsing, the population
builder, and the fitness keys every multi-objective genome records whatever
its task -- the circuit's size (:func:`structural_fitness`) and, under
device-card noise, its predicted hardware cost (:func:`hardware_fitness`).
Each entry point supplies its own task fitness keys and its own noise gap.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from src.circuits.circuit import CircuitGenome
from src.evolution.moo.base_population import MultiObjectivePopulationBase
from src.evolution.moo.nsga2 import NSGA2
from src.evolution.moo.nsga3 import NSGA3
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.noise.device_card import HARDWARE_OBJECTIVES
from src.noise.pennylane_noise_model import PennyLaneNoiseModel
from src.utils.restart import RestartState

#: Fitness keys computed from a genome's structure rather than from training.
STRUCTURAL_OBJECTIVES: tuple[str, ...] = ("n_enabled_gates", "n_parameters")

#: The objectives used when ``--objectives`` is not given.
DEFAULT_OBJECTIVES: list[str] = ["loss:1", "n_enabled_gates:1"]

#: The multi-objective population sub-commands and the class each builds.
POPULATION_CLASSES: dict[str, type[MultiObjectivePopulationBase]] = {
    "nsga2": NSGA2,
    "nsga3": NSGA3,
}


def structural_fitness(genome: CircuitGenome) -> dict[str, float]:
    """Measures the size of a genome's quantum circuit.

    Only enabled gates count: a disabled gate is carried by the genome but is
    not part of the circuit it builds. Encoder and decoder weights are not
    counted.

    Args:
        genome: The genome to measure.

    Returns:
        ``n_enabled_gates``, the number of enabled gates, and ``n_parameters``,
        the number of parameters those gates hold.
    """

    enabled = [gate for gate in genome.gates if gate.enabled]
    return {
        "n_enabled_gates": float(len(enabled)),
        "n_parameters": float(sum(len(gate.parameters) for gate in enabled)),
    }


def hardware_fitness(genome: CircuitGenome) -> dict[str, float]:
    """The device card's predicted cost of running a genome, when it has one.

    Computed from the genome's translation into card gates, without any
    simulation (see :func:`src.noise.device_card.hardware_metrics`).

    Args:
        genome: The genome, whose ``noise_*`` hyperparameters say whether it
            runs under device-card noise.

    Returns:
        ``p_fail``, ``total_time_ns`` and ``n_entanglers`` under the genome's
        card, or nothing when it has no device-card noise.
    """

    model = PennyLaneNoiseModel.from_hyperparameters(genome.hyperparameters)
    if model.noise_type != "device_card":
        return {}
    return model.hardware_metrics(genome)


def add_population_strategies(parser: argparse.ArgumentParser) -> None:
    """Adds the multi-objective population sub-commands to a parser.

    Args:
        parser: The parser to add the ``population_strategy`` sub-commands to.

    Returns:
        None. Mutates ``parser`` by adding a required ``population_strategy``
        sub-command with ``nsga2`` and ``nsga3`` choices, each carrying that
        strategy's own arguments.
    """

    populations = parser.add_subparsers(
        dest="population_strategy",
        required=True,
        help="Specify the multi-objective algorithm that manages the population.",
    )
    NSGA2.initialize_parser(
        populations.add_parser("nsga2", help="Use a steady-state NSGA-II population.")
    )
    NSGA3.initialize_parser(
        populations.add_parser("nsga3", help="Use a steady-state NSGA-III population.")
    )


def add_objectives_argument(
    parser: argparse.ArgumentParser,
    available: Sequence[str],
    noise_gap_objectives: Sequence[str],
) -> None:
    """Adds ``--objectives`` to a multi-objective entry point's parser.

    Args:
        parser: The parser to add the flag to.
        available: Every objective name the entry point records, listed in the
            flag's help.
        noise_gap_objectives: The names among ``available`` that are recorded
            only under noise, named in the help as needing it.

    Returns:
        None. Mutates ``parser`` by adding ``--objectives`` (default
        :data:`DEFAULT_OBJECTIVES`).
    """

    parser.add_argument(
        "--objectives",
        nargs="+",
        default=DEFAULT_OBJECTIVES,
        metavar="NAME:SIGN",
        help=(
            "Objectives to optimize, as NAME:SIGN with sign 1 to minimize or -1 to "
            f"maximize (a bare NAME minimizes). Names: {', '.join(available)} "
            f"({', '.join(HARDWARE_OBJECTIVES)} need --noise_device_card; "
            f"{', '.join(noise_gap_objectives)} need any noise). "
            "At least two are required. Like -ms and -ps, it takes every value up to "
            "the next flag, so do not put it directly before the nsga2/nsga3 sub-command."
        ),
    )


def parse_objectives(
    specifications: list[str], available: Sequence[str]
) -> list[ObjectiveSpec]:
    """Turns ``--objectives`` values into objective specifications.

    Args:
        specifications: Each objective as ``NAME:SIGN`` or a bare ``NAME``.
        available: The objective names the entry point records.

    Returns:
        One :class:`ObjectiveSpec` per specification, in the order given.

    Raises:
        ValueError: If a specification is malformed, names an unknown or
            repeated objective, has a sign other than ``1`` or ``-1``, or fewer
            than two objectives are given.
    """

    objectives: list[ObjectiveSpec] = []
    for specification in specifications:
        name, _, sign_text = specification.partition(":")
        if not name:
            raise ValueError(f"invalid objective {specification!r}: it has no name.")
        if name not in available:
            raise ValueError(
                f"unknown objective {name!r}; choose from {', '.join(available)}."
            )
        if any(objective.name == name for objective in objectives):
            raise ValueError(f"objective {name!r} is given more than once.")
        try:
            sign = float(sign_text) if sign_text else 1.0
        except ValueError as error:
            raise ValueError(
                f"invalid sign {sign_text!r} for objective {name!r}; use 1 or -1."
            ) from error
        if sign not in (1.0, -1.0):
            raise ValueError(
                f"invalid sign {sign_text!r} for objective {name!r}; use 1 or -1."
            )
        objectives.append(ObjectiveSpec(name=name, sign=sign))

    if len(objectives) < 2:
        raise ValueError("multi-objective optimization needs at least two objectives.")

    return objectives


def objectives_noise_error(
    objectives: Sequence[ObjectiveSpec],
    args: argparse.Namespace,
    noise_gap_objectives: Sequence[str],
) -> str | None:
    """Checks that the chosen objectives are recorded under the run's noise.

    Args:
        objectives: The parsed ``--objectives``.
        args: Parsed arguments carrying the noise flags.
        noise_gap_objectives: The entry point's objectives that are recorded
            only under noise.

    Returns:
        A message for ``parser.error`` when a hardware objective is chosen
        without ``--noise_device_card`` or a noise-gap objective without any
        noise, otherwise ``None``.
    """

    needs_card = [o.name for o in objectives if o.name in HARDWARE_OBJECTIVES]
    if needs_card and args.noise_device_card is None:
        return f"{', '.join(needs_card)} come from a device card; give --noise_device_card."
    needs_noise = [o.name for o in objectives if o.name in noise_gap_objectives]
    noiseless = (
        args.noise_device_card is None
        and args.noise_calibration is None
        and args.noise_type == "none"
    )
    if needs_noise and noiseless:
        return (
            f"{', '.join(needs_noise)} compare a noisy genome with its noiseless self; "
            "give a noise setting (e.g. --noise_device_card or --noise_type)."
        )
    return None


def build_population(
    args: argparse.Namespace,
    restart_state: RestartState | None,
    available: Sequence[str],
) -> MultiObjectivePopulationBase:
    """Builds the run's NSGA-II or NSGA-III population.

    Args:
        args: Parsed (possibly restarted) arguments carrying the population
            sub-command, its flags, ``--objectives`` and ``--seed``.
        restart_state: The stopped run being continued, or ``None`` for a new
            run.
        available: The objective names the entry point records.

    Returns:
        The population, restored from ``restart_state`` when given.
    """

    population_class = POPULATION_CLASSES[args.population_strategy]
    keywords: dict[str, int | None] = {}
    if population_class is NSGA3:
        keywords["reference_divisions"] = args.reference_divisions

    population = population_class(
        max_population_size=args.max_population_size,
        objectives=parse_objectives(args.objectives, available),
        tournament_size=args.tournament_size,
        seed=args.seed,
        **keywords,
    )

    if restart_state is not None:
        population.restore(restart_state)

    return population
