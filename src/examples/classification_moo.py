"""Run multi-objective EXAQC classification experiments.

This entry point runs the same search as ``src.examples.classification`` --
same datasets, encoders, decoders, trainer flags and archive -- but replaces the
single-objective population strategies with NSGA-II or NSGA-III, so the search
keeps a Pareto front over two or more objectives instead of a single ranking.

Every genome's fitness holds the standard classification keys (``loss`` and
``target_metric``, the mean class accuracy) plus the structural keys
``n_enabled_gates`` (the number of enabled quantum gates) and ``n_parameters``
(the number of parameters on those gates). Under device-card noise
(``--noise_device_card``) it also holds the card's simulation-free hardware
keys ``p_fail`` (the chance that any gate or wait errs), ``total_time_ns`` (the
circuit's duration) and ``n_entanglers`` (its ``cx`` count, routing included).
Under any noise it holds ``noise_gap`` and ``noise_gap_accuracy``: how far the
trained genome's validation loss and accuracy move (in either direction) when
its noise is removed. Any of these can be chosen as an objective with ``--objectives NAME:SIGN``,
where a sign of ``1`` minimizes and ``-1`` maximizes. The default minimizes
loss and the number of enabled gates.

Example::

    python3 -m src.examples.classification_moo \\
        --dataset iris \\
        --input_qubits 4 \\
        --output_qubits 2 \\
        --number_genomes 200 \\
        --objectives loss:1 n_enabled_gates:1 \\
        --out_dir results/iris_nsga2 \\
        nsga2 --max_population_size 30
"""

from __future__ import annotations

import argparse

from src.circuits.circuit import CircuitGenome
from src.evolution.moo import command_line
from src.evolution.moo.base_population import MultiObjectivePopulationBase
from src.evolution.moo.command_line import (  # noqa: F401 (re-exported)
    DEFAULT_OBJECTIVES,
    POPULATION_CLASSES,
    STRUCTURAL_OBJECTIVES,
    add_population_strategies,
    hardware_fitness,
    structural_fitness,
)
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.examples import classification
from src.noise.device_card import HARDWARE_OBJECTIVES
from src.noise.pennylane_noise_model import PennyLaneNoiseModel
from src.objectives.classification_objective import ClassificationObjective
from src.utils.restart import RestartState

#: How much the noise costs a trained genome: validation loss with noise minus
#: without, and validation accuracy without noise minus with (both lower is
#: better). Recorded only for genomes run with noise.
NOISE_GAP_OBJECTIVES: tuple[str, ...] = ("noise_gap", "noise_gap_accuracy")

#: Every fitness key a multi-objective classification genome records, and so
#: every name ``--objectives`` accepts. The hardware objectives
#: (:data:`~src.noise.device_card.HARDWARE_OBJECTIVES`) are recorded only
#: under ``--noise_device_card``, the noise gap only under any noise.
AVAILABLE_OBJECTIVES: tuple[str, ...] = (
    "loss",
    "target_metric",
    *STRUCTURAL_OBJECTIVES,
    *HARDWARE_OBJECTIVES,
    *NOISE_GAP_OBJECTIVES,
)


class MultiObjectiveClassificationObjective(ClassificationObjective):
    """Classification objective that also records the circuit's size and cost.

    Trains and scores a genome exactly as :class:`ClassificationObjective`
    does, then adds :func:`structural_fitness`'s keys, and under device-card
    noise :func:`hardware_fitness`'s, so the population can trade accuracy off
    against circuit size, predicted failure rate and duration.
    """

    def __call__(self, genome: CircuitGenome) -> None:
        """Trains a genome and assigns its classification and structural fitness.

        Args:
            genome: Genome to train and evaluate.

        Returns:
            None. Sets ``genome.fitness`` (and
            ``genome.metadata["initial_fitness"]``, when the trainer recorded
            the inherited weights' metrics) to the classification fitness plus
            ``n_enabled_gates`` and ``n_parameters``, under device-card
            noise ``p_fail``, ``total_time_ns`` and ``n_entanglers``, and
            under any noise ``noise_gap`` and ``noise_gap_accuracy`` (see
            :meth:`noise_gap_fitness`).
        """

        super().__call__(genome)

        structure = {
            **structural_fitness(genome),
            **hardware_fitness(genome),
            **self.noise_gap_fitness(genome),
        }
        genome.fitness.update(structure)
        if genome.metadata.get("initial_fitness") is not None:
            # the inherited weights were only scored with noise, so their
            # noise gap is unknown
            genome.metadata["initial_fitness"].update(
                {k: v for k, v in structure.items() if k not in NOISE_GAP_OBJECTIVES}
            )

    def noise_gap_fitness(self, genome: CircuitGenome) -> dict[str, float]:
        """Measures how much a trained noisy genome's noise actually costs it.

        The genome's best weights are rebuilt without any noise and scored on
        the validation set once more; the gap is taken against the validation
        metrics the noisy training recorded for the same weights. One extra
        noiseless validation pass per genome.

        Args:
            genome: A genome this objective has just trained.

        Returns:
            ``noise_gap`` (the absolute difference between validation loss
            with and without noise; lower is better, near 0 when the noise
            barely matters) and ``noise_gap_accuracy`` (the same for validation
            mean class accuracy), or nothing when the genome runs without noise.
        """

        if not PennyLaneNoiseModel.from_hyperparameters(
            genome.hyperparameters
        ).is_noisy():
            return {}
        trainer = self.trainer
        # the same genome, best weights included, built without its noise
        clean = CircuitGenome.from_dict(genome.to_dict())
        clean.initialize_model(noise_model=PennyLaneNoiseModel())
        clean.hybrid_model.to(trainer.device)
        noiseless = trainer.get_metrics(
            clean,
            dataloader=trainer.validation_dataloader,
            loss_function=trainer.validation_loss_function,
        )
        noisy = genome.metadata["best_validation_metrics"]
        return {
            # absolute: a signed gap is minimized by genomes that are far worse
            # *without* noise (their loss explodes), which a search exploits
            "noise_gap": abs(float(noisy["loss"]) - float(noiseless["loss"])),
            "noise_gap_accuracy": abs(
                float(noiseless["mean_class_accuracy"]["mean"])
                - float(noisy["mean_class_accuracy"]["mean"])
            ),
        }


def build_parser() -> argparse.ArgumentParser:
    """Creates the multi-objective classification command-line parser.

    Returns:
        The classification parser (see
        :func:`src.examples.classification.build_parser`) with the
        multi-objective population sub-commands and ``--objectives``.
    """

    parser = classification.build_parser(
        add_population_strategies=add_population_strategies
    )
    parser.description = (
        "Run multi-objective EXAQC classification on UCI and image datasets with "
        "NSGA-II or NSGA-III."
    )
    command_line.add_objectives_argument(
        parser, AVAILABLE_OBJECTIVES, NOISE_GAP_OBJECTIVES
    )
    return parser


def parse_objectives(specifications: list[str]) -> list[ObjectiveSpec]:
    """Turns ``--objectives`` values into classification objective specifications.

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
    """Builds the run's NSGA-II or NSGA-III population over classification objectives.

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
    """Runs a multi-objective classification experiment.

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

    classification.run(
        parser,
        args,
        build_population=build_population,
        objective_class=MultiObjectiveClassificationObjective,
    )


if __name__ == "__main__":
    main()
