"""Tests for Darwinian, Lamarckian, and Baldwinian inheritance.

The objective used here takes one real optimizer step on the encoder and shifts
a quantum gate parameter, so a test cannot pass merely because training left
the weights alone. Darwinian evaluation forces the training budget to zero, and
the objective honors that the way the trainers do.
"""

from __future__ import annotations

import argparse
from typing import Any

import pytest
import torch

from src.circuits.circuit import CircuitGenome, Gate
from src.circuits.encoder import LinearEncoder
from src.circuits.registers import expand_registers
from src.evolution.exaqc import EXAQC
from src.evolution.learning_inheritance import (
    BALDWINIAN,
    DARWINIAN,
    LAMARCKIAN,
    clone_complete_genome,
    pack_worker_response,
    unpack_worker_response,
)
from src.evolution.objective import evaluate_genome
from src.evolution.steady_state_islands import SteadyStateIslands
from src.evolution.steady_state_population import SteadyStatePopulation
from src.utils.genome_archive import GenomeArchive, load_genome_dict
from src.utils.restart import RestartState, differing_arguments, restart_arguments


def compare(left: CircuitGenome, right: CircuitGenome) -> int:
    """Orders genomes by ``target_metric``, higher first.

    Args:
        left: The first genome.
        right: The second genome.

    Returns:
        Negative when ``left`` should sort before ``right``.
    """

    left_value = float((left.fitness or {}).get("target_metric", 0.0))
    right_value = float((right.fitness or {}).get("target_metric", 0.0))
    return (right_value > left_value) - (right_value < left_value)


def make_genome() -> CircuitGenome:
    """Builds a genome with one parameterized gate and a linear encoder.

    Returns:
        The genome, at its birth parameters, with a training budget of one epoch.
    """

    genome = CircuitGenome(
        genome_number=3,
        input_qubits=expand_registers({"i": 1}),
        output_qubits=expand_registers({"i": 1}),
        target="pennylane",
    )
    genome.hyperparameters = {"epochs": 1}
    genome.metadata = {
        "parent_genomes": [1],
        "generated_by": ["mutation"],
        "history": [{"epoch": 0}],
    }
    genome.add_existing_gate(
        Gate(
            depth=0.2,
            method_name="ry",
            qubits=[("i", 0)],
            parameters={"phi": 0.25},
            innovation_number=1,
            target="pennylane",
            enabled=True,
        )
    )
    genome.encoder = LinearEncoder(2, 2)
    genome.decoder = None
    return genome


def train(genome: CircuitGenome) -> None:
    """Moves a gate parameter and takes one SGD step on the encoder.

    Also overwrites provenance keys, so a transfer test can see that those
    stay on the genotype.

    Args:
        genome: The genome training is allowed to modify.

    Returns:
        None. Sets fitness and evaluation metadata and updates parameters.
    """

    genome.metadata["parent_genomes"] = [99]
    genome.metadata["generated_by"] = ["crossover"]
    genome.metadata["initial_fitness"] = {"loss": 1.0, "target_metric": 0.1}
    genome.metadata["best_epoch"] = 1
    genome.fitness = {"loss": 0.2, "target_metric": 0.9}
    genome.gates[0].parameters["phi"] = float(genome.gates[0].parameters["phi"]) + 1.0
    optimizer = torch.optim.SGD(genome.encoder.parameters(), lr=1.0)
    optimizer.zero_grad()
    loss = genome.encoder.layer.weight.sum()
    loss.backward()
    optimizer.step()


def score(genome: CircuitGenome) -> None:
    """Trains unless the training budget was forced to zero.

    Args:
        genome: The genome to score. A zero ``epochs`` and ``episodes`` budget
            is the Darwinian case: fitness is the birth-weight score and the
            parameters stay put.

    Returns:
        None. Sets fitness. Trains ``genome`` when either budget is positive.
    """

    epochs = int(genome.hyperparameters.get("epochs", 1))
    episodes = int(genome.hyperparameters.get("episodes", 1))
    if epochs <= 0 and episodes <= 0:
        genome.metadata["initial_fitness"] = {"loss": 1.0, "target_metric": 0.1}
        genome.metadata["training_episode_metrics"] = []
        genome.metadata["best_epoch"] = 0
        genome.fitness = {"loss": 1.0, "target_metric": 0.1}
        return
    train(genome)


def gate_phi(genome: CircuitGenome) -> float:
    """Returns the ``ry`` angle on the genome's only gate.

    Args:
        genome: A genome built by :func:`make_genome`.

    Returns:
        The ``phi`` parameter.
    """

    return float(genome.gates[0].parameters["phi"])


def encoder_weight(genome: CircuitGenome) -> torch.Tensor:
    """Returns a detached copy of the encoder weight.

    Args:
        genome: A genome with a :class:`LinearEncoder`.

    Returns:
        A clone of ``encoder.layer.weight``.
    """

    return genome.encoder.layer.weight.detach().clone()


def test_clone_does_not_share_parameters_or_metadata() -> None:
    """Training the clone leaves the genotype's parameters and metadata alone."""

    genome = make_genome()
    birth_phi = gate_phi(genome)
    birth_weight = encoder_weight(genome)
    phenotype = clone_complete_genome(genome)

    assert phenotype.encoder is not genome.encoder
    assert phenotype.gates[0] is not genome.gates[0]
    assert phenotype.metadata is not genome.metadata
    phenotype.metadata["history"].append({"epoch": 1})
    train(phenotype)

    assert gate_phi(genome) == birth_phi
    assert torch.allclose(encoder_weight(genome), birth_weight)
    assert genome.metadata["history"] == [{"epoch": 0}]
    assert genome.metadata["parent_genomes"] == [1]
    assert gate_phi(phenotype) == birth_phi + 1.0
    assert not torch.allclose(encoder_weight(phenotype), birth_weight)


def test_lamarckian_evaluation_matches_training_the_genome() -> None:
    """The default mode trains the genome that was passed in and returns no checkpoint."""

    direct = make_genome()
    wrapped = clone_complete_genome(direct)
    train(direct)
    checkpoint = evaluate_genome(train, wrapped, inheritance_mode=LAMARCKIAN)

    assert checkpoint is None
    assert gate_phi(wrapped) == gate_phi(direct)
    assert torch.allclose(encoder_weight(wrapped), encoder_weight(direct))
    assert wrapped.fitness == direct.fitness
    assert wrapped.metadata["inheritance_mode"] == LAMARCKIAN
    assert "evaluation_seconds" in wrapped.metadata["timing"]


def test_baldwinian_evaluation_keeps_birth_parameters_and_learned_fitness() -> None:
    """Selection fitness comes from the phenotype; reproduction state does not."""

    genome = make_genome()
    birth_phi = gate_phi(genome)
    birth_weight = encoder_weight(genome)
    checkpoint = evaluate_genome(train, genome, inheritance_mode=BALDWINIAN)

    assert checkpoint is not None
    assert gate_phi(genome) == birth_phi
    assert torch.allclose(encoder_weight(genome), birth_weight)
    assert genome.fitness == {"loss": 0.2, "target_metric": 0.9}
    assert genome.metadata["initial_fitness"]["loss"] == 1.0
    assert genome.metadata["best_epoch"] == 1
    assert genome.metadata["parent_genomes"] == [1]
    assert genome.metadata["generated_by"] == ["mutation"]
    assert genome.metadata["inheritance_mode"] == BALDWINIAN
    assert "evaluation_seconds" in genome.metadata["timing"]
    assert checkpoint["metadata"]["checkpoint_role"] == "learned"
    assert checkpoint["gates"][0]["parameters"]["phi"] == birth_phi + 1.0

    child = genome.copy(genome_number=4)
    child.encoder = genome.encoder.copy()
    assert gate_phi(child) == birth_phi
    assert torch.allclose(encoder_weight(child), birth_weight)


def test_darwinian_evaluation_keeps_birth_parameters_and_budget() -> None:
    """No training runs, and the genome does not keep a zero training budget."""

    genome = make_genome()
    birth_phi = gate_phi(genome)
    birth_weight = encoder_weight(genome)
    checkpoint = evaluate_genome(score, genome, inheritance_mode=DARWINIAN)

    assert checkpoint is None
    assert gate_phi(genome) == birth_phi
    assert torch.allclose(encoder_weight(genome), birth_weight)
    assert genome.fitness == {"loss": 1.0, "target_metric": 0.1}
    assert genome.metadata["training_episode_metrics"] == []
    assert genome.metadata["inheritance_mode"] == DARWINIAN
    assert genome.hyperparameters == {"epochs": 1}
    assert "episodes" not in genome.hyperparameters


def test_learned_checkpoint_round_trips_through_the_archive(tmp_path) -> None:
    """The archive keeps birth weights in the genome and trained weights beside it.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    genome = make_genome()
    birth_phi = gate_phi(genome)
    checkpoint = evaluate_genome(train, genome, inheritance_mode=BALDWINIAN)
    archive = GenomeArchive.create(
        str(tmp_path), arguments={"inheritance_mode": BALDWINIAN}
    )
    try:
        archive.add_genome(genome, insertion=1, learned_checkpoint=checkpoint)
    finally:
        archive.close()

    with GenomeArchive.open_readonly(str(tmp_path)) as reader:
        stored = reader.get_genome_dict(genome.genome_number)
        learned = reader.get_learned_checkpoint(genome.genome_number)
        assert reader.has_learned_checkpoint(genome.genome_number) is True

    assert stored["gates"][0]["parameters"]["phi"] == birth_phi
    assert stored["fitness"]["target_metric"] == 0.9
    assert learned["gates"][0]["parameters"]["phi"] == birth_phi + 1.0
    reloaded = CircuitGenome.from_dict(learned)
    assert gate_phi(reloaded) == birth_phi + 1.0
    assert reloaded.fitness == genome.fitness


def test_restart_keeps_a_missing_mode_as_lamarckian() -> None:
    """An archive without the flag cannot be continued as another mode."""

    state = RestartState(
        archive_path="run",
        arguments={"max_population_size": 4},
        run_info={},
    )
    baldwinian = argparse.Namespace(
        inheritance_mode=BALDWINIAN, max_population_size=4, number_genomes=10
    )
    assert differing_arguments(state, baldwinian)["inheritance_mode"] == (
        LAMARCKIAN,
        BALDWINIAN,
    )
    assert restart_arguments(state, baldwinian).inheritance_mode == LAMARCKIAN

    darwinian = argparse.Namespace(
        inheritance_mode=DARWINIAN, max_population_size=4, number_genomes=10
    )
    assert differing_arguments(state, darwinian)["inheritance_mode"] == (
        LAMARCKIAN,
        DARWINIAN,
    )

    recorded = RestartState(
        archive_path="run",
        arguments={"inheritance_mode": BALDWINIAN, "max_population_size": 4},
        run_info={},
    )
    lamarckian = argparse.Namespace(
        inheritance_mode=LAMARCKIAN, max_population_size=4, number_genomes=10
    )
    assert differing_arguments(recorded, lamarckian)["inheritance_mode"] == (
        BALDWINIAN,
        LAMARCKIAN,
    )
    assert restart_arguments(recorded, lamarckian).inheritance_mode == BALDWINIAN


def test_worker_payload_is_bare_without_a_checkpoint_and_split_for_baldwinian() -> None:
    """Lamarckian and Darwinian workers send one genome dict; Baldwinian workers send both."""

    genome = make_genome()
    bare = pack_worker_response(genome, None)
    assert "learned_checkpoint" not in bare
    restored, checkpoint = unpack_worker_response(bare)
    assert checkpoint is None
    assert restored.genome_number == genome.genome_number

    trained = evaluate_genome(train, genome, inheritance_mode=BALDWINIAN)
    payload = pack_worker_response(genome, trained)
    heritable, learned = unpack_worker_response(payload)
    assert gate_phi(heritable) == 0.25
    assert learned is not None
    assert learned["gates"][0]["parameters"]["phi"] == 1.25


def _strategy(name: str) -> Any:
    """Builds a population strategy that keeps one evaluated genome.

    Args:
        name: ``steady_state`` or ``islands``.

    Returns:
        The strategy.

    Raises:
        ValueError: If ``name`` is not one of those two.
    """

    if name == "steady_state":
        return SteadyStatePopulation(4, compare)
    if name == "islands":
        return SteadyStateIslands(2, 2, compare, islands_to_extinct=0)
    raise ValueError(name)


@pytest.mark.parametrize("mode", [LAMARCKIAN, BALDWINIAN, DARWINIAN])
@pytest.mark.parametrize("strategy_name", ["steady_state", "islands"])
def test_each_population_retains_the_mode_s_parameters(
    mode: str, strategy_name: str
) -> None:
    """Each strategy keeps learned weights or birth weights, matching the mode.

    Args:
        mode: ``lamarckian``, ``baldwinian`` or ``darwinian``.
        strategy_name: Which population receives the evaluated genome.
    """

    genome = make_genome()
    birth_phi = gate_phi(genome)
    evaluate_genome(score, genome, inheritance_mode=mode)
    population = _strategy(strategy_name)
    population.insert_genome(genome, current_genome_number=genome.genome_number)
    held = population.get_population()
    assert len(held) == 1
    expected = birth_phi + 1.0 if mode == LAMARCKIAN else birth_phi
    assert gate_phi(held[0]) == expected
    assert held[0].metadata["inheritance_mode"] == mode


def test_inheritance_mode_defaults_to_lamarckian() -> None:
    """The shared search parser keeps today's behavior unless asked otherwise."""

    parser = argparse.ArgumentParser()
    EXAQC.initialize_parser(parser)
    argv = [
        "--mutation_strategy",
        "uniform",
        "1",
        "1",
        "--parent_strategy",
        "uniform",
        "2",
        "2",
    ]
    args = parser.parse_args(argv)
    assert args.inheritance_mode == LAMARCKIAN
    assert (
        parser.parse_args([*argv, "--inheritance_mode", "darwinian"]).inheritance_mode
        == DARWINIAN
    )
    with pytest.raises(SystemExit):
        parser.parse_args([*argv, "--inheritance_mode", "acquired"])


def test_load_learned_checkpoint_requires_an_archive(tmp_path) -> None:
    """A JSON path cannot select the learned checkpoint; the archive can.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    genome = make_genome()
    checkpoint = evaluate_genome(train, genome, inheritance_mode=BALDWINIAN)
    archive = GenomeArchive.create(str(tmp_path), arguments={})
    try:
        archive.add_genome(genome, insertion=1, learned_checkpoint=checkpoint)
    finally:
        archive.close()

    loaded = load_genome_dict(
        archive=str(tmp_path), genome_number=3, learned_checkpoint=True
    )
    assert loaded["gates"][0]["parameters"]["phi"] == 1.25
    json_path = tmp_path / "genome.json"
    json_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="learned checkpoint"):
        load_genome_dict(genome_path=str(json_path), learned_checkpoint=True)
