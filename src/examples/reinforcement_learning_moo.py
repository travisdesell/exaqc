"""Run multi-objective EXAQC reinforcement-learning experiments.

This entry point runs the same search as ``src.examples.reinforcement_learning``
-- same environments, algorithms, trainer flags, noise and archive -- but
replaces the single-objective population strategies with NSGA-II or NSGA-III,
so the search keeps a Pareto front over two or more objectives instead of a
single ranking. It is the reinforcement-learning counterpart of
``src.examples.classification_moo`` and shares its command-line pieces
(:mod:`src.evolution.moo.command_line`).

Every genome's fitness holds the standard reinforcement-learning keys
(``loss``, the negative weighted mean return, and ``target_metric``, the
evaluation return) plus the structural keys ``n_enabled_gates`` and
``n_parameters``. Under device-card noise (``--noise_device_card``) it also
holds the card's simulation-free hardware keys ``p_fail``, ``total_time_ns``
and ``n_entanglers``. Under any noise it holds ``noise_gap``: how far the
trained genome's evaluation return moves (in either direction) when its noise
is removed, measured on the same evaluation episodes, with the noiseless
return itself kept as ``noiseless_eval_return_mean``. Any of the objective
keys can be chosen with ``--objectives NAME:SIGN``, where a sign of ``1``
minimizes and ``-1`` maximizes. The default minimizes loss and the number of
enabled gates.

Example::

    python3 -m src.examples.reinforcement_learning_moo \\
        --env cartpole --algo reinforce \\
        --input_qubits 4 --output_qubits 2 \\
        -ms uniform 1 3 -ps uniform 2 3 \\
        --number_genomes 200 \\
        --objectives loss:1 n_enabled_gates:1 \\
        --out_dir results/cartpole_nsga2 \\
        nsga2 --max_population_size 30
"""

from __future__ import annotations

import argparse

from src.circuits.circuit import CircuitGenome
from src.evolution.moo import command_line
from src.evolution.moo.base_population import MultiObjectivePopulationBase
from src.evolution.moo.command_line import (
    STRUCTURAL_OBJECTIVES,
    hardware_fitness,
    structural_fitness,
)
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.examples import reinforcement_learning
from src.noise.device_card import HARDWARE_OBJECTIVES
from src.noise.pennylane_noise_model import PennyLaneNoiseModel
from src.objectives.reinforcement_learning_objective import (
    ReinforcementLearningObjective,
)
from src.utils.restart import RestartState

#: How much the noise costs a trained genome: the absolute difference between
#: its evaluation return with and without noise (lower is better). Recorded
#: only for genomes run with noise.
NOISE_GAP_OBJECTIVES: tuple[str, ...] = ("noise_gap",)

#: Every fitness key ``--objectives`` accepts. The hardware objectives
#: (:data:`~src.noise.device_card.HARDWARE_OBJECTIVES`) are recorded only
#: under ``--noise_device_card``, the noise gap only under any noise.
AVAILABLE_OBJECTIVES: tuple[str, ...] = (
    "loss",
    "target_metric",
    *STRUCTURAL_OBJECTIVES,
    *HARDWARE_OBJECTIVES,
    *NOISE_GAP_OBJECTIVES,
)


class MultiObjectiveReinforcementLearningObjective(ReinforcementLearningObjective):
    """Reinforcement-learning objective that also records the circuit's size and cost.

    Trains and scores a genome exactly as
    :class:`ReinforcementLearningObjective` does, then adds
    :func:`~src.evolution.moo.command_line.structural_fitness`'s keys, under
    device-card noise
    :func:`~src.evolution.moo.command_line.hardware_fitness`'s, and under any
    noise the noise gap (:meth:`noise_gap_fitness`).
    """

    def __call__(self, genome: CircuitGenome) -> None:
        """Trains a genome and assigns its reinforcement-learning and structural fitness.

        Args:
            genome: Genome to train and evaluate.

        Returns:
            None. Sets ``genome.fitness`` (and
            ``genome.metadata["initial_fitness"]``, when the trainer recorded
            the inherited weights' metrics) to the reinforcement-learning
            fitness plus ``n_enabled_gates`` and ``n_parameters``, under
            device-card noise ``p_fail``, ``total_time_ns`` and
            ``n_entanglers``, and under any noise ``noise_gap`` and
            ``noiseless_eval_return_mean`` (see :meth:`noise_gap_fitness`).
        """

        super().__call__(genome)

        structure = {**structural_fitness(genome), **hardware_fitness(genome)}
        genome.fitness.update(structure)
        genome.fitness.update(self.noise_gap_fitness(genome))
        if genome.metadata.get("initial_fitness") is not None:
            # the inherited weights were only evaluated with noise, so their
            # noise gap is unknown
            genome.metadata["initial_fitness"].update(structure)

    def noise_gap_fitness(self, genome: CircuitGenome) -> dict[str, float]:
        """Measures how much a trained noisy genome's noise actually costs it.

        The genome's best weights are rebuilt without any noise and evaluated
        once more, on the same evaluation episodes (the recorded
        ``evaluation_seed``) and under the same policy regime; the gap is taken
        against the evaluation return the noisy training recorded for the same
        weights. One extra noiseless evaluation (``--eval_episodes`` episodes)
        per genome.

        Args:
            genome: A genome this objective has just trained.

        Returns:
            ``noise_gap`` (the absolute difference between the evaluation
            return with and without noise; lower is better, near 0 when the
            noise barely matters) and ``noiseless_eval_return_mean`` (the
            noiseless evaluation return), or nothing when the genome runs
            without noise.
        """

        if not PennyLaneNoiseModel.from_hyperparameters(
            genome.hyperparameters
        ).is_noisy():
            return {}
        trainer = self.trainer
        # the same genome, best weights included, built without its noise
        clean = CircuitGenome.from_dict(genome.to_dict())
        clean.initialize_model(noise_model=PennyLaneNoiseModel())
        hyperparameters = trainer.resolve_hyperparameters(clean)
        # evaluate on the episodes the noisy evaluation used
        hyperparameters.eval_seed = genome.metadata["evaluation_seed"]
        noiseless = trainer.evaluate(clean, self.environment, hyperparameters)
        noisy = genome.metadata["best_validation_metrics"]
        return {
            # absolute: a signed gap is minimized by genomes that do far worse
            # *without* noise, which a search exploits
            "noise_gap": abs(
                float(noisy["return_mean"]) - float(noiseless["return_mean"])
            ),
            "noiseless_eval_return_mean": float(noiseless["return_mean"]),
        }


def build_parser() -> argparse.ArgumentParser:
    """Creates the multi-objective reinforcement-learning command-line parser.

    Returns:
        The reinforcement-learning parser (see
        :func:`src.examples.reinforcement_learning.build_parser`) with the
        multi-objective population sub-commands and ``--objectives``.
    """

    parser = reinforcement_learning.build_parser(
        add_population_strategies=command_line.add_population_strategies
    )
    parser.description = (
        "Evolve quantum genomes for reinforcement learning with multi-objective "
        "EXAQC (NSGA-II or NSGA-III)."
    )
    command_line.add_objectives_argument(
        parser, AVAILABLE_OBJECTIVES, NOISE_GAP_OBJECTIVES
    )
    # the single-objective RL entry point has no --seed (its episodes are
    # seeded by --training_seed / --eval_seed); NSGA's selection needs one
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the NSGA-II / NSGA-III population's selection.",
    )
    return parser


def parse_objectives(specifications: list[str]) -> list[ObjectiveSpec]:
    """Turns ``--objectives`` values into reinforcement-learning objective specifications.

    Args:
        specifications: Each objective as ``NAME:SIGN`` or a bare ``NAME``.

    Returns:
        One :class:`ObjectiveSpec` per specification, in the order given.

    Raises:
        ValueError: As :func:`src.evolution.moo.command_line.parse_objectives`
            does, with :data:`AVAILABLE_OBJECTIVES` as the known names.
    """

    return command_line.parse_objectives(specifications, AVAILABLE_OBJECTIVES)


def build_population(
    args: argparse.Namespace, restart_state: RestartState | None
) -> MultiObjectivePopulationBase:
    """Builds the run's NSGA-II or NSGA-III population over reinforcement-learning objectives.

    Args:
        args: Parsed (possibly restarted) arguments carrying the population
            sub-command, its flags, ``--objectives`` and ``--seed``.
        restart_state: The stopped run being continued, or ``None`` for a new
            run.

    Returns:
        The population, restored from ``restart_state`` when given.
    """

    return command_line.build_population(args, restart_state, AVAILABLE_OBJECTIVES)


def main() -> None:
    """Runs a multi-objective reinforcement-learning experiment.

    Returns:
        None. Runs the search to completion.
    """

    parser = build_parser()
    args = parser.parse_args()

    try:
        objectives = parse_objectives(args.objectives)
    except ValueError as error:
        parser.error(str(error))
    message = command_line.objectives_noise_error(
        objectives, args, NOISE_GAP_OBJECTIVES
    )
    if message is not None:
        parser.error(message)

    reinforcement_learning.run(
        parser,
        args,
        build_population=build_population,
        objective_class=MultiObjectiveReinforcementLearningObjective,
    )


if __name__ == "__main__":
    main()
