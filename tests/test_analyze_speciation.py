"""Smoke tests for the speciation-study analysis tools."""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis.analyze_speciation import main
from src.analysis.speciation_study import (
    analyze_archive,
    select_finalist,
    validation_score,
)
from src.circuits.circuit import CircuitGenome, Gate
from src.circuits.decoder import LinearDecoder
from src.circuits.encoder import LinearEncoder
from src.circuits.registers import expand_registers
from src.evolution.steady_state_speciation import SteadyStateSpeciation
from src.objectives.classification_objective import compare
from src.utils.genome_archive import GenomeArchive


def _ry(innovation_number: int, depth: float, phi: float, wire: int = 0) -> Gate:
    """Builds one enabled PennyLane ``ry`` gate.

    Args:
        innovation_number: Historical marking.
        depth: Circuit depth in ``(0, 1)``.
        phi: Rotation angle.
        wire: Input-register wire index.

    Returns:
        The gate.
    """

    return Gate(
        depth=depth,
        method_name="ry",
        qubits=[("i", wire)],
        parameters={"phi": phi},
        innovation_number=innovation_number,
        target="pennylane",
        enabled=True,
    )


def _genome(
    genome_number: int,
    gates: list[Gate],
    loss: float,
    score: float,
    *,
    discarded: bool = False,
) -> CircuitGenome:
    """Builds a small evaluated classification genome.

    Args:
        genome_number: Genome identity.
        gates: Circuit gates.
        loss: Minimized fitness loss.
        score: Validation mean class accuracy.
        discarded: Whether the genome was discarded at insertion.

    Returns:
        The genome, ready to archive.
    """

    genome = CircuitGenome(
        genome_number=genome_number,
        input_qubits=expand_registers({"i": 2}),
        output_qubits=expand_registers({"i": 2}),
        target="pennylane",
        task="classification",
        task_target="iris",
    )
    for gate in gates:
        genome.add_existing_gate(gate)
    genome.encoder = LinearEncoder(n_inputs=4, n_outputs=2)
    genome.decoder = LinearDecoder(n_inputs=4, n_outputs=3)
    genome.hyperparameters = {
        "quantum_input_mode": "ry",
        "quantum_output_mode": "probs",
        "encoding": "linear",
        "decoding": "linear",
        "seed": 0,
    }
    genome.fitness = {"loss": loss, "target_metric": score}
    genome.metadata = {
        "best_validation_metrics": {"mean_class_accuracy": {"mean": score}},
        "best_epoch": 3,
        "insert_type": "discarded" if discarded else "inserted",
        "initial_fitness": {"loss": loss + 0.1, "target_metric": max(score - 0.1, 0.0)},
    }
    if discarded:
        genome.metadata["discard_reason"] = "worse_than_population"
    return genome


def _write_smoke_archive(tmp_path: Path) -> Path:
    """Writes a small speciation archive for the analysis tools.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        The run directory holding ``genomes.sqlar``.
    """

    run_dir = tmp_path / "smoke"
    archive = GenomeArchive.create(str(run_dir))
    population = SteadyStateSpeciation(
        max_population_size=4,
        compare=compare,
        species_threshold=10.0,
        circuit_distance="both",
        max_species_size=2,
        population_cutoff=4,
    )
    genomes = [
        _genome(1, [_ry(1, 0.2, 0.1)], 0.8, 0.40),
        _genome(2, [_ry(1, 0.3, 0.2), _ry(2, 0.6, 0.4, 1)], 0.6, 0.55),
        _genome(3, [_ry(3, 0.4, 1.2, 1)], 0.9, 0.35),
        _genome(4, [_ry(1, 0.25, 0.15)], 0.5, 0.70),
        _genome(5, [_ry(4, 0.7, 0.8)], 1.1, 0.20, discarded=True),
    ]
    for insertion, genome in enumerate(genomes, start=1):
        population.insert_genome(genome)
        archive.add_genome(
            genome,
            insertion,
            species=genome.metadata.get("species_id"),
        )
        archive.record_population(insertion, population.get_population())
    archive.close()
    return run_dir


def test_finalist_uses_validation_score_and_earliest_tie() -> None:
    """The finalist is the best validation score, with ties going earlier."""

    genomes = [
        (
            1,
            1,
            {
                "genome_number": 1,
                "metadata": {
                    "best_validation_metrics": {"mean_class_accuracy": {"mean": 0.4}}
                },
            },
        ),
        (
            2,
            2,
            {
                "genome_number": 2,
                "metadata": {
                    "best_validation_metrics": {"mean_class_accuracy": {"mean": 0.7}}
                },
            },
        ),
        (
            3,
            3,
            {
                "genome_number": 3,
                "metadata": {
                    "best_validation_metrics": {"mean_class_accuracy": {"mean": 0.7}}
                },
            },
        ),
    ]
    assert validation_score(genomes[1][2]) == 0.7
    finalist = select_finalist(genomes)
    assert finalist["genome_number"] == 2
    assert finalist["validation_score"] == 0.7


def test_smoke_archive_analyses_run(tmp_path: Path) -> None:
    """Every study analysis runs on a smoke archive.

    Args:
        tmp_path: Pytest temporary directory.
    """

    run_dir = _write_smoke_archive(tmp_path)
    report = analyze_archive(
        str(run_dir),
        budget=5,
        species_threshold=10.0,
        circuit_distance="both",
        max_population_size=4,
        max_species_size=2,
        window_start=1,
        window_end=5,
        agreement_mode="structure",
        score=True,
    )
    assert report["evaluated"] == 5
    assert report["finalist"]["genome_number"] == 4
    assert report["replay"]["final_occupancy"] >= 1
    assert report["replay"]["final_species_count"] >= 1
    assert report["occupancy"]["final"] >= 1
    assert "1.00" in report["diversity"]
    assert report["discard_reasons"]["evaluated"] == 5
    assert report["training_work"]["evaluated"] == 5
    assert report["species_agreement"]["evaluated"] == 5
    assert 0.0 <= report["held_out"]["held_out_score"] <= 1.0


def test_cli_writes_json_report(tmp_path: Path) -> None:
    """The CLI writes a JSON report for a smoke archive.

    Args:
        tmp_path: Pytest temporary directory.
    """

    run_dir = _write_smoke_archive(tmp_path)
    output = tmp_path / "report.json"
    main(
        [
            "--archive",
            str(run_dir),
            "--budget",
            "5",
            "--species_threshold",
            "10.0",
            "--max_population_size",
            "4",
            "--max_species_size",
            "2",
            "--window_start",
            "1",
            "--window_end",
            "5",
            "--agreement_mode",
            "weights",
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text())
    assert report["finalist"]["genome_number"] == 4
    assert "species_agreement" in report
