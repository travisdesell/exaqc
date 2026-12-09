"""Analysis scripts skip the unevaluated seed while archives keep it for ancestry."""

from __future__ import annotations

from typing import Any

from src.analysis.analyze_genome_generation import get_group_metrics as generation_metrics
from src.analysis.analyze_uniform_counts import get_group_metrics as uniform_metrics
from src.utils.genome_archive import GenomeArchive


class FakeGenome:
    """Minimal serializable genome for analysis fixtures.

    Args:
        genome_number: Genome identity.
        fitness: Fitness dict, or ``None`` for the unevaluated seed.
        metadata: Genome metadata.
        gates: Serialized gates.
        parents: Parent genome numbers.
    """

    def __init__(
        self,
        genome_number: int,
        fitness: dict[str, Any] | None,
        metadata: dict[str, Any],
        gates: list[dict[str, Any]] | None = None,
        parents: list[int] | None = None,
    ) -> None:
        self.genome_number = genome_number
        self.fitness = fitness
        self.metadata = metadata
        self.gates = gates or []
        self.parents = parents or []

    def to_dict(self) -> dict[str, Any]:
        """Returns the archive serialization.

        Returns:
            A genome dict matching what analysis scripts read.
        """

        return {
            "genome_number": self.genome_number,
            "fitness": self.fitness,
            "metadata": self.metadata,
            "gates": self.gates,
            "parents": self.parents,
        }


def _write_run_with_seed(directory: Any) -> str:
    """Writes a run archive that includes an unevaluated seed and one child.

    Args:
        directory: Destination run directory.

    Returns:
        The run directory path as a string.
    """

    seed = FakeGenome(
        0,
        fitness=None,
        metadata={"insert_type": "seed", "generated_by": []},
    )
    child = FakeGenome(
        1,
        fitness={"test_acc": 0.75, "loss": 0.25},
        metadata={
            "insert_type": "global_best",
            "generated_by": ["add_gate"],
            "parent_genomes": [0],
        },
        gates=[{"parameters": {"theta": 0.1}}],
        parents=[0],
    )
    with GenomeArchive.create(str(directory)) as archive:
        archive.add_genome(seed, insertion=0)
        archive.add_genome(child, insertion=1)
    return str(directory)


def test_analyze_genome_generation_skips_unevaluated_seed(tmp_path: Any) -> None:
    """Insertion-rate analysis ignores the seed and still reads evaluated genomes.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    run_dir = _write_run_with_seed(tmp_path / "seed_run")
    counts, metrics, n_gates, n_parameters = generation_metrics([run_dir], "test_acc")

    assert "add_gate" in counts
    assert counts["add_gate"]["global_best"] == 1
    assert counts["add_gate"]["total"] == 1
    assert "seed" not in counts
    assert metrics["test_acc"] == [0.75]
    assert metrics["n_gates"] == [1]
    assert metrics["n_parameters"] == [1]
    assert n_gates == 1
    assert n_parameters == 1


def test_analyze_uniform_counts_skips_unevaluated_seed(tmp_path: Any) -> None:
    """Uniform-count analysis ignores the seed and still reads evaluated genomes.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    run_dir = _write_run_with_seed(tmp_path / "uniform_seed_run")
    mutation_df: dict[str, list[Any]] = {
        "Experiment": [],
        "N": [],
        "Rate (%)": [],
    }
    crossover_df: dict[str, list[Any]] = {
        "Experiment": [],
        "N": [],
        "Rate (%)": [],
    }

    best_n_gates, best_n_parameters, best_fitness = uniform_metrics(
        mutation_df,
        crossover_df,
        [run_dir],
        experiment="uniform_seed",
        group=None,
    )

    assert best_fitness == [0.75]
    assert best_n_gates == [1]
    assert best_n_parameters == [1]
