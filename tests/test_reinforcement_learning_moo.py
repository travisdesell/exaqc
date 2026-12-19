"""Tests for the multi-objective reinforcement-learning entry point."""

from __future__ import annotations

import pytest

from src.circuits.circuit import CircuitGenome
from src.examples import reinforcement_learning_moo
from src.examples.reinforcement_learning_moo import (
    AVAILABLE_OBJECTIVES,
    NOISE_GAP_OBJECTIVES,
    build_parser,
    parse_objectives,
)
from src.evolution.moo.command_line import objectives_noise_error

#: The required flags. ``-ms``, ``-ps`` and ``--objectives`` take every value
#: up to the next flag, so the list ends on single-valued flags and every
#: ``--objectives`` below goes before it, keeping a flag between them and the
#: population sub-command.
_BASE: list[str] = [
    "-ms",
    "uniform",
    "1",
    "3",
    "-ps",
    "uniform",
    "2",
    "3",
    "--env",
    "cartpole",
    "--algo",
    "reinforce",
    "--input_qubits",
    "4",
    "--output_qubits",
    "2",
]


def test_parser_takes_the_rl_flags_objectives_and_nsga_sub_commands() -> None:
    """The parser is the RL one with ``--objectives``, ``--seed`` and NSGA."""

    args = build_parser().parse_args(
        [*_BASE, "--objectives", "loss:1", "noise_gap:1", "--episodes", "5", "nsga3"]
    )
    assert args.env == "cartpole"
    assert args.episodes == 5
    assert args.objectives == ["loss:1", "noise_gap:1"]
    assert args.population_strategy == "nsga3"
    assert args.seed == 0

    default = build_parser().parse_args([*_BASE, "nsga2"])
    assert default.objectives == ["loss:1", "n_enabled_gates:1"]

    with pytest.raises(SystemExit):
        build_parser().parse_args([*_BASE, "steady_state"])


def test_objectives_are_the_rl_ones() -> None:
    """RL has one noise gap (on the return) and no accuracy gap."""

    assert NOISE_GAP_OBJECTIVES == ("noise_gap",)
    assert "noise_gap_accuracy" not in AVAILABLE_OBJECTIVES
    names = [o.name for o in parse_objectives(["target_metric:-1", "p_fail"])]
    assert names == ["target_metric", "p_fail"]
    with pytest.raises(ValueError, match="unknown objective"):
        parse_objectives(["loss", "noise_gap_accuracy"])
    with pytest.raises(ValueError, match="at least two"):
        parse_objectives(["loss"])


def test_noise_dependent_objectives_need_noise() -> None:
    """``p_fail`` needs a device card and ``noise_gap`` any noise."""

    parser = build_parser()
    noiseless = parser.parse_args(["--objectives", "loss", "p_fail", *_BASE, "nsga2"])
    message = objectives_noise_error(
        parse_objectives(noiseless.objectives), noiseless, NOISE_GAP_OBJECTIVES
    )
    assert message is not None and "device card" in message

    gap = parser.parse_args(["--objectives", "loss", "noise_gap", *_BASE, "nsga2"])
    message = objectives_noise_error(
        parse_objectives(gap.objectives), gap, NOISE_GAP_OBJECTIVES
    )
    assert message is not None and "noise" in message

    noisy = parser.parse_args(
        [
            "--objectives",
            "loss",
            "noise_gap",
            *_BASE,
            "--noise_type",
            "depolarizing",
            "--noise_p_1q",
            "0.001",
            "--noise_p_2q",
            "0.01",
            "nsga2",
        ]
    )
    assert (
        objectives_noise_error(
            parse_objectives(noisy.objectives), noisy, NOISE_GAP_OBJECTIVES
        )
        is None
    )


@pytest.mark.parametrize("noisy", [True, False])
def test_objective_records_size_and_a_noise_gap_on_the_same_episodes(
    noisy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trained genome gets its size, and under noise a noiseless re-evaluation.

    The re-evaluation must run the genome without noise and on the evaluation
    episodes the noisy evaluation used (its recorded ``evaluation_seed``), so
    the gap measures the noise and not different episodes.

    Args:
        noisy: Whether the genome runs with depolarizing noise.
        monkeypatch: Spies on the trainer's evaluations.
    """

    from src.examples.reinforcement_learning_moo import (
        MultiObjectiveReinforcementLearningObjective,
    )
    from src.noise.pennylane_noise_model import PennyLaneNoiseModel
    from tests.reinforcement_trainer_test_utils import (
        build_rl_genome,
        build_trainer,
        make_test_environment,
    )

    trainer = build_trainer("reinforce")
    genome, features = build_rl_genome(
        genome_number=1,
        target="pennylane",
        complexity="shallow",
        encoder_name="linear",
        decoder_name="linear",
        trainer=trainer,
    )
    if noisy:
        genome.hyperparameters.update(noise_type="depolarizing", noise_p=0.2)
    environment = make_test_environment(features)

    evaluations: list[tuple[object, int]] = []
    evaluate = trainer.evaluate

    def spy(evaluated: object, env: object, hp: object) -> dict[str, float]:
        """Records each evaluation's genome and seed, then evaluates.

        Args:
            evaluated: The genome being evaluated.
            env: The environment.
            hp: The resolved hyperparameters.

        Returns:
            The trainer's own evaluation.
        """

        evaluations.append((evaluated, hp.eval_seed))
        return evaluate(evaluated, env, hp)

    # the noise each model build runs with: None means the genome's own
    builds: list[object | None] = []
    initialize_model = CircuitGenome.initialize_model

    def recording_initialize_model(
        self: CircuitGenome, noise_model: object | None = None
    ) -> None:
        """Records the noise a model is built with, then builds it.

        Args:
            self: The genome whose model is built.
            noise_model: The overriding noise model, if any.

        Returns:
            None. Builds the genome's model as usual.
        """

        builds.append(noise_model)
        initialize_model(self, noise_model=noise_model)

    monkeypatch.setattr(trainer, "evaluate", spy)
    monkeypatch.setattr(CircuitGenome, "initialize_model", recording_initialize_model)
    objective = MultiObjectiveReinforcementLearningObjective(
        environment=environment, trainer=trainer
    )

    objective(genome)

    assert genome.fitness["n_enabled_gates"] > 0
    assert "n_parameters" in genome.fitness
    assert "n_enabled_gates" in genome.metadata["initial_fitness"]
    assert "p_fail" not in genome.fitness  # no device card
    if not noisy:
        assert "noise_gap" not in genome.fitness
        assert all(evaluated is genome for evaluated, _ in evaluations)
        return

    # every training evaluation was of the genome itself; the last one is the
    # noiseless copy, built without noise, on the recorded evaluation episodes
    *training, (clean, seed) = evaluations
    assert all(evaluated is genome for evaluated, _ in training)
    assert clean is not genome
    assert seed == genome.metadata["evaluation_seed"]
    assert isinstance(builds[-1], PennyLaneNoiseModel)
    assert not builds[-1].is_noisy()
    noisy_return = genome.metadata["best_validation_metrics"]["return_mean"]
    noiseless_return = genome.fitness["noiseless_eval_return_mean"]
    assert genome.fitness["noise_gap"] == pytest.approx(
        abs(noisy_return - noiseless_return)
    )
    assert "noise_gap" not in genome.metadata["initial_fitness"]


def test_main_rejects_a_noise_gap_without_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``main`` stops with a parser error before any search is built.

    Args:
        monkeypatch: Sets ``sys.argv``.
    """

    monkeypatch.setattr(
        "sys.argv",
        [
            "reinforcement_learning_moo",
            "--objectives",
            "loss",
            "noise_gap",
            *_BASE,
            "nsga2",
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        reinforcement_learning_moo.main()
    assert stopped.value.code == 2
