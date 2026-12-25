"""Analysis helpers for the EXAQC speciation study.

These functions read a run's ``genomes.sqlar`` archive and compute the
quantities the study uses to calibrate T and to report RQ1-RQ3:
threshold replay, finalist selection, held-out scoring, species agreement,
occupancy, diversity, discard reasons, and training work.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

from src.circuits.circuit import CircuitGenome
from src.datasets.classification_loaders import (
    IMAGE_DATASETS,
    UCI_DATASETS,
    get_image_test_dataloader,
    get_uci_dataloaders,
    get_uci_test_dataloader,
)
from src.evolution.steady_state_speciation import SteadyStateSpeciation
from src.metrics.mean_class_accuracy import MeanClassAccuracy
from src.objectives.classification_objective import compare as compare_by_loss
from src.objectives.reinforcement_learning_objective import make_environment
from src.trainer.reinforcement_trainer import select_action
from src.trainer.supervised_trainer import SupervisedTrainer
from src.utils.genome_archive import GenomeArchive, is_unevaluated_seed

#: Held-out RL seeds. They sit above every seed training can draw.
HELD_OUT_RL_SEED_START = 3_000_000_000
HELD_OUT_RL_EPISODES = 100

#: Fractions of the evaluation budget at which diversity is reported.
DIVERSITY_FRACTIONS: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)


def compare_by_fitness_loss(genome_a: CircuitGenome, genome_b: CircuitGenome) -> int:
    """Orders two genomes by minimized ``fitness["loss"]``.

    Args:
        genome_a: First genome.
        genome_b: Second genome.

    Returns:
        Negative when ``genome_a`` is better, positive when ``genome_b`` is
        better, and zero when their losses are equal.
    """

    return compare_by_loss(genome_a, genome_b)


def iter_evaluated_genomes(
    archive: GenomeArchive,
) -> Iterator[tuple[int, int, dict[str, Any]]]:
    """Yields evaluated genomes in master insertion order.

    Args:
        archive: An open run archive.

    Yields:
        ``(insertion, genome_number, genome_dict)`` for every stored genome
        that is not the unevaluated seed stub.
    """

    rows = archive.connection.execute(
        "SELECT genome_number, insertion FROM genomes "
        "ORDER BY COALESCE(insertion, genome_number), genome_number"
    ).fetchall()
    for genome_number, insertion in rows:
        genome = archive.get_genome_dict(int(genome_number))
        if is_unevaluated_seed(genome):
            continue
        yield int(insertion if insertion is not None else genome_number), int(
            genome_number
        ), genome


def load_evaluated_genomes(
    archive: GenomeArchive, budget: int | None = None
) -> list[tuple[int, int, dict[str, Any]]]:
    """Loads the first ``budget`` evaluated genomes in insertion order.

    Args:
        archive: An open run archive.
        budget: Maximum number of evaluated genomes to keep. ``None`` keeps
            every evaluated genome.

    Returns:
        The loaded ``(insertion, genome_number, genome_dict)`` rows.

    Raises:
        ValueError: If ``budget`` is not positive.
    """

    if budget is not None and budget < 1:
        raise ValueError(f"budget must be a positive integer, but found: {budget}")
    genomes = list(iter_evaluated_genomes(archive))
    if budget is None:
        return genomes
    return genomes[:budget]


def validation_score(genome: dict[str, Any]) -> float:
    """Returns the validation score used to choose a finalist.

    Classification uses ``metadata.best_validation_metrics.mean_class_accuracy.mean``.
    Reinforcement learning uses ``metadata.best_validation_metrics.return_mean``.
    If those records are missing, ``fitness.target_metric`` is used.

    Args:
        genome: A serialized evaluated genome.

    Returns:
        The validation score. Higher is better.

    Raises:
        ValueError: If the genome records no usable validation score.
    """

    metadata = genome.get("metadata") or {}
    best = metadata.get("best_validation_metrics") or {}
    accuracy = best.get("mean_class_accuracy")
    if isinstance(accuracy, dict) and "mean" in accuracy:
        return float(accuracy["mean"])
    if "return_mean" in best:
        return float(best["return_mean"])
    fitness = genome.get("fitness") or {}
    if "target_metric" in fitness:
        return float(fitness["target_metric"])
    raise ValueError(
        f"genome {genome.get('genome_number')} records no validation score"
    )


def select_finalist(
    genomes: Sequence[tuple[int, int, dict[str, Any]]],
) -> dict[str, Any]:
    """Selects one finalist from evaluated genomes in insertion order.

    The finalist is the genome with the highest validation score. Ties go to
    the earliest insertion.

    Args:
        genomes: Evaluated genomes as ``(insertion, genome_number, dict)``.

    Returns:
        A dict with ``genome_number``, ``insertion``, and ``validation_score``.

    Raises:
        ValueError: If ``genomes`` is empty.
    """

    if not genomes:
        raise ValueError("cannot select a finalist from an empty evaluation list")

    best: dict[str, Any] | None = None
    for insertion, genome_number, genome in genomes:
        score = validation_score(genome)
        candidate = {
            "genome_number": genome_number,
            "insertion": insertion,
            "validation_score": score,
        }
        if best is None or score > best["validation_score"]:
            best = candidate
    assert best is not None
    return best


def replay_speciation(
    genomes: Sequence[tuple[int, int, dict[str, Any]]],
    *,
    species_threshold: float,
    circuit_distance: str,
    max_population_size: int,
    max_species_size: int,
    w_encoder: float = 1.0 / 3.0,
    w_circuit: float = 1.0 / 3.0,
    w_decoder: float = 1.0 / 3.0,
) -> dict[str, Any]:
    """Replays evaluated genomes through speciation at one threshold and mode.

    Args:
        genomes: Evaluated genomes in insertion order.
        species_threshold: Join threshold T.
        circuit_distance: ``structure``, ``weights``, or ``both``.
        max_population_size: Global capacity P.
        max_species_size: Per-species cap S.
        w_encoder: Encoder distance weight.
        w_circuit: Circuit distance weight.
        w_decoder: Decoder distance weight.

    Returns:
        Occupancy and species-count series, plus the species assigned to each
        genome that received one.
    """

    population = SteadyStateSpeciation(
        max_population_size=max_population_size,
        compare=compare_by_fitness_loss,
        species_threshold=species_threshold,
        circuit_distance=circuit_distance,  # type: ignore[arg-type]
        w_encoder=w_encoder,
        w_circuit=w_circuit,
        w_decoder=w_decoder,
        max_species_size=max_species_size,
        population_cutoff=max_population_size,
    )
    occupancy: list[int] = []
    species_counts: list[int] = []
    assignments: dict[int, int] = {}
    for _insertion, genome_number, serialized in genomes:
        genome = CircuitGenome.from_dict(serialized)
        population.insert_genome(genome)
        occupancy.append(len(population.get_population()))
        species_counts.append(len(population.species_list))
        species_id = genome.metadata.get("species_id")
        if isinstance(species_id, int):
            assignments[genome_number] = species_id
    return {
        "occupancy": occupancy,
        "species_counts": species_counts,
        "assignments": assignments,
        "final_occupancy": occupancy[-1] if occupancy else 0,
        "final_species_count": species_counts[-1] if species_counts else 0,
    }


def window_median(values: Sequence[float], start: int, end: int) -> float | None:
    """Returns the median of ``values`` over the 1-based inclusive window.

    Args:
        values: Series indexed by evaluation count, first evaluation at 1.
        start: First evaluation in the window.
        end: Last evaluation in the window.

    Returns:
        The median, or ``None`` if the window is empty.
    """

    if start < 1 or end < start:
        return None
    window = list(values[start - 1 : end])
    if not window:
        return None
    return float(np.median(np.asarray(window, dtype=float)))


def species_agreement(
    left: dict[int, int],
    right: dict[int, int],
    genome_numbers: Iterable[int],
) -> dict[str, Any]:
    """Compares two species assignments with the adjusted Rand index.

    Only genomes that received a species in both replays are compared.

    Args:
        left: Species id by genome number from the first replay.
        right: Species id by genome number from the second replay.
        genome_numbers: Genome numbers that were evaluated.

    Returns:
        The adjusted Rand index, the compared count, and the compared share.
    """

    evaluated = list(genome_numbers)
    shared = [number for number in evaluated if number in left and number in right]
    share = (len(shared) / len(evaluated)) if evaluated else 0.0
    if len(shared) < 2:
        score = 1.0 if shared and left[shared[0]] == right[shared[0]] else 0.0
        if not shared:
            score = 0.0
    else:
        score = float(
            adjusted_rand_score(
                [left[number] for number in shared],
                [right[number] for number in shared],
            )
        )
    return {
        "adjusted_rand_index": score,
        "compared": len(shared),
        "evaluated": len(evaluated),
        "share": share,
    }


def population_membership(
    archive: GenomeArchive,
) -> list[tuple[int, set[int]]]:
    """Reconstructs population membership after each recorded insertion.

    Args:
        archive: An open run archive.

    Returns:
        ``(step, member genome numbers)`` pairs in step order.
    """

    members: set[int] = set()
    snapshots: list[tuple[int, set[int]]] = []
    for step, added, removed in archive.connection.execute(
        "SELECT step, added, removed FROM population_events ORDER BY step"
    ):
        members.difference_update(json.loads(removed or "[]"))
        members.update(json.loads(added or "[]"))
        snapshots.append((int(step), set(members)))
    return snapshots


def occupancy_series(archive: GenomeArchive) -> list[int]:
    """Returns the retained population size after each recorded insertion.

    Args:
        archive: An open run archive.

    Returns:
        Occupancy values in insertion order.
    """

    return [len(members) for _step, members in population_membership(archive)]


def enabled_gate_wire_set(genome: dict[str, Any]) -> frozenset[tuple[Any, ...]]:
    """Returns the enabled gate-type and wire set of a serialized genome.

    Args:
        genome: A serialized genome.

    Returns:
        Pairs of gate method name and qubit tuple.
    """

    items: set[tuple[Any, ...]] = set()
    for gate in genome.get("gates") or []:
        if not gate.get("enabled", True):
            continue
        qubits = tuple(
            tuple(qubit) if isinstance(qubit, list) else qubit
            for qubit in (gate.get("qubits") or [])
        )
        items.add((gate.get("method_name"), qubits))
    return frozenset(items)


def jaccard_distance(
    left: frozenset[tuple[Any, ...]], right: frozenset[tuple[Any, ...]]
) -> float:
    """Returns the Jaccard distance between two gate-and-wire sets.

    Args:
        left: First set.
        right: Second set.

    Returns:
        ``1 - |intersection| / |union|``, or ``0`` when both sets are empty.
    """

    union = left | right
    if not union:
        return 0.0
    return 1.0 - (len(left & right) / len(union))


def mean_pairwise_diversity(genomes: Sequence[dict[str, Any]]) -> float:
    """Returns the mean pairwise Jaccard distance of a genome collection.

    Args:
        genomes: Serialized genomes.

    Returns:
        The mean distance, or ``0`` when fewer than two genomes are given.
    """

    if len(genomes) < 2:
        return 0.0
    sets = [enabled_gate_wire_set(genome) for genome in genomes]
    total = 0.0
    pairs = 0
    for index, left in enumerate(sets):
        for right in sets[index + 1 :]:
            total += jaccard_distance(left, right)
            pairs += 1
    return total / pairs


def diversity_at_budget_fractions(
    archive: GenomeArchive,
    genomes: Sequence[tuple[int, int, dict[str, Any]]],
    budget: int,
) -> dict[str, float]:
    """Reports population diversity at fractions of the evaluation budget.

    Args:
        archive: An open run archive.
        genomes: Evaluated genomes in insertion order, used to look up JSON.
        budget: Evaluation budget B.

    Returns:
        Mean pairwise diversity keyed by the budget fraction.
    """

    by_number = {genome_number: genome for _ins, genome_number, genome in genomes}
    snapshots = population_membership(archive)
    membership_at = {step: members for step, members in snapshots}
    results: dict[str, float] = {}
    for fraction in DIVERSITY_FRACTIONS:
        step = max(1, int(math.ceil(fraction * budget)))
        members = membership_at.get(step)
        if members is None:
            earlier = [recorded for recorded in membership_at if recorded <= step]
            members = membership_at[max(earlier)] if earlier else set()
        present = [
            by_number[number] for number in sorted(members) if number in by_number
        ]
        results[f"{fraction:.2f}"] = mean_pairwise_diversity(present)
    return results


def discard_reasons(
    archive: GenomeArchive, budget: int | None = None
) -> dict[str, Any]:
    """Counts discard reasons among the first ``budget`` evaluated genomes.

    Args:
        archive: An open run archive.
        budget: Evaluation budget. ``None`` uses every evaluated genome.

    Returns:
        Counts by reason, the discarded total, and the discarded share.
    """

    genomes = load_evaluated_genomes(archive, budget)
    counts: dict[str, int] = {}
    discarded = 0
    for _insertion, genome_number, genome in genomes:
        row = archive.connection.execute(
            "SELECT insert_type, discard_reason FROM genomes WHERE genome_number = ?",
            (genome_number,),
        ).fetchone()
        insert_type = (
            row[0] if row else (genome.get("metadata") or {}).get("insert_type")
        )
        reason = row[1] if row else (genome.get("metadata") or {}).get("discard_reason")
        if insert_type == "discarded" or reason:
            discarded += 1
            key = str(reason or "discarded")
            counts[key] = counts.get(key, 0) + 1
    total = len(genomes)
    return {
        "evaluated": total,
        "discarded": discarded,
        "share": (discarded / total) if total else 0.0,
        "reasons": counts,
    }


def training_work(archive: GenomeArchive, budget: int | None = None) -> dict[str, Any]:
    """Summarizes training work over the first ``budget`` evaluated genomes.

    Args:
        archive: An open run archive.
        budget: Evaluation budget. ``None`` uses every evaluated genome.

    Returns:
        Totals and means for evaluation time, kept training steps, and
        target-metric gain.
    """

    genomes = load_evaluated_genomes(archive, budget)
    evaluation_seconds = 0.0
    timed = 0
    steps: list[float] = []
    gains: list[float] = []
    for _insertion, genome_number, genome in genomes:
        row = archive.connection.execute(
            "SELECT evaluation_seconds, target_gain FROM genomes WHERE genome_number = ?",
            (genome_number,),
        ).fetchone()
        if row and isinstance(row[0], (int, float)):
            evaluation_seconds += float(row[0])
            timed += 1
        if row and isinstance(row[1], (int, float)) and math.isfinite(float(row[1])):
            gains.append(float(row[1]))
        metadata = genome.get("metadata") or {}
        if "best_epoch" in metadata:
            steps.append(float(metadata["best_epoch"]))
        elif "best_episode" in metadata:
            steps.append(float(metadata["best_episode"]))
    return {
        "evaluated": len(genomes),
        "evaluation_seconds": evaluation_seconds,
        "timed_genomes": timed,
        "mean_kept_training_step": (sum(steps) / len(steps)) if steps else None,
        "mean_target_gain": (sum(gains) / len(gains)) if gains else None,
    }


def _task_of(genome: CircuitGenome) -> tuple[str, str]:
    """Returns the task and task target recorded on a genome.

    Args:
        genome: A reconstructed genome.

    Returns:
        ``(task, task_target)``.

    Raises:
        ValueError: If the genome does not record both fields.
    """

    if not genome.task or not genome.task_target:
        raise ValueError(
            f"genome {genome.genome_number} does not record task and task_target"
        )
    return genome.task, genome.task_target


def score_classification_genome(
    genome: CircuitGenome,
    *,
    data_dir: str = "data",
    batch_size: int = 32,
    download: bool = True,
) -> dict[str, Any]:
    """Scores a classification genome on its held-out test protocol.

    Image datasets use the official test split. Breast cancer uses the reserved
    15% test rows of the stratified 70/15/15 split. Other tabular datasets use
    the held-out portion of the current loader.

    Args:
        genome: Trained classification genome.
        data_dir: Dataset directory.
        batch_size: Evaluation batch size.
        download: Whether missing image data may be downloaded.

    Returns:
        Test metrics, including mean class accuracy.

    Raises:
        ValueError: If the genome's dataset is unsupported.
    """

    _task, dataset = _task_of(genome)
    genome.initialize_model()
    if dataset in IMAGE_DATASETS:
        testing_loader = get_image_test_dataloader(
            dataset,
            data_dir=data_dir,
            batch_size=batch_size,
            download=download,
        )
    elif dataset == "breast_cancer":
        seed = int((genome.hyperparameters or {}).get("seed", 0))
        testing_loader = get_uci_test_dataloader(
            dataset,
            batch_size=batch_size,
            seed=seed,
        )
    elif dataset in UCI_DATASETS:
        seed = int((genome.hyperparameters or {}).get("seed", 0))
        _training, testing_loader = get_uci_dataloaders(
            dataset,
            batch_size=batch_size,
            seed=seed,
        )
    else:
        raise ValueError(f"unsupported classification dataset: {dataset}")

    testing_loss = torch.nn.CrossEntropyLoss(
        weight=testing_loader.label_weights,
        reduction="mean",
    )
    trainer = SupervisedTrainer(
        training_dataloader=testing_loader,
        validation_dataloader=testing_loader,
        testing_dataloader=testing_loader,
        training_loss_function=testing_loss,
        validation_loss_function=testing_loss,
        testing_loss_function=testing_loss,
        metrics={"mean_class_accuracy": MeanClassAccuracy(testing_loader.n_labels)},
    )
    return trainer.test(genome)


def score_rl_genome(
    genome: CircuitGenome,
    *,
    episodes: int = HELD_OUT_RL_EPISODES,
    seed_start: int = HELD_OUT_RL_SEED_START,
) -> dict[str, Any]:
    """Scores an RL genome with greedy held-out episodes.

    Args:
        genome: Trained RL genome.
        episodes: Number of held-out episodes.
        seed_start: First held-out environment seed.

    Returns:
        Mean return, standard deviation, and the per-episode returns.

    Raises:
        ValueError: If ``episodes`` is not positive.
    """

    if episodes < 1:
        raise ValueError(f"episodes must be a positive integer, but found: {episodes}")
    _task, env_name = _task_of(genome)
    genome.initialize_model()
    genome.clear_quantum_dropout()
    environment = make_environment(env_name)
    max_steps = int((genome.hyperparameters or {}).get("max_steps", 500))
    returns: list[float] = []
    for episode in range(episodes):
        env = environment.make()
        observation, _ = env.reset(seed=seed_start + episode)
        episode_return = 0.0
        for _ in range(max_steps):
            action = select_action(genome, environment, observation, stochastic=False)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(episode_return)
    values = np.asarray(returns, dtype=float)
    return {
        "return_mean": float(values.mean()),
        "return_std": float(values.std()),
        "episodes": episodes,
        "seed_start": seed_start,
        "returns": returns,
    }


def score_finalist(
    archive: GenomeArchive,
    finalist: dict[str, Any],
    *,
    data_dir: str = "data",
    batch_size: int = 32,
    download: bool = True,
    rl_episodes: int = HELD_OUT_RL_EPISODES,
) -> dict[str, Any]:
    """Scores one selected finalist on the held-out protocol for its task.

    Args:
        archive: An open run archive.
        finalist: The dict returned by :func:`select_finalist`.
        data_dir: Classification dataset directory.
        batch_size: Classification evaluation batch size.
        download: Whether missing image data may be downloaded.
        rl_episodes: Held-out RL episode count.

    Returns:
        The finalist identity plus the held-out score.

    Raises:
        ValueError: If the genome's task is unsupported.
    """

    serialized = archive.get_genome_dict(int(finalist["genome_number"]))
    genome = CircuitGenome.from_dict(serialized)
    task, _target = _task_of(genome)
    if task == "classification":
        metrics = score_classification_genome(
            genome,
            data_dir=data_dir,
            batch_size=batch_size,
            download=download,
        )
        score = float(metrics["mean_class_accuracy"]["mean"])
    elif task == "reinforcement_learning":
        metrics = score_rl_genome(genome, episodes=rl_episodes)
        score = float(metrics["return_mean"])
    else:
        raise ValueError(f"held-out scoring does not support task {task!r}")
    return {
        **finalist,
        "task": task,
        "held_out_score": score,
        "metrics": metrics,
    }


def analyze_archive(
    archive_path: str,
    *,
    budget: int,
    species_threshold: float,
    circuit_distance: str,
    max_population_size: int,
    max_species_size: int,
    w_encoder: float = 1.0 / 3.0,
    w_circuit: float = 1.0 / 3.0,
    w_decoder: float = 1.0 / 3.0,
    window_start: int = 1001,
    window_end: int = 1500,
    agreement_mode: str | None = None,
    agreement_threshold: float | None = None,
    score: bool = False,
    data_dir: str = "data",
    download: bool = True,
    rl_episodes: int = HELD_OUT_RL_EPISODES,
) -> dict[str, Any]:
    """Runs the study analyses on one archive.

    Args:
        archive_path: A ``genomes.sqlar`` file or the run directory holding one.
        budget: Evaluation budget B.
        species_threshold: Replay threshold T.
        circuit_distance: Replay mode.
        max_population_size: Replay capacity P.
        max_species_size: Replay per-species cap S.
        w_encoder: Encoder distance weight.
        w_circuit: Circuit distance weight.
        w_decoder: Decoder distance weight.
        window_start: First evaluation of the calibration window.
        window_end: Last evaluation of the calibration window.
        agreement_mode: Optional second replay mode for species agreement.
        agreement_threshold: Optional second replay threshold.
        score: Whether to score the finalist on held-out data.
        data_dir: Classification dataset directory.
        download: Whether missing image data may be downloaded.
        rl_episodes: Held-out RL episode count.

    Returns:
        A JSON-serializable analysis report.
    """

    archive = GenomeArchive.open_readonly(archive_path)
    try:
        genomes = load_evaluated_genomes(archive, budget)
        replay = replay_speciation(
            genomes,
            species_threshold=species_threshold,
            circuit_distance=circuit_distance,
            max_population_size=max_population_size,
            max_species_size=max_species_size,
            w_encoder=w_encoder,
            w_circuit=w_circuit,
            w_decoder=w_decoder,
        )
        finalist = select_finalist(genomes)
        occupancy = occupancy_series(archive)
        report: dict[str, Any] = {
            "archive": archive.path,
            "budget": budget,
            "evaluated": len(genomes),
            "replay": {
                "circuit_distance": circuit_distance,
                "species_threshold": species_threshold,
                "final_occupancy": replay["final_occupancy"],
                "final_species_count": replay["final_species_count"],
                "window_median_occupancy": window_median(
                    replay["occupancy"], window_start, window_end
                ),
                "window_median_species_count": window_median(
                    replay["species_counts"], window_start, window_end
                ),
            },
            "finalist": finalist,
            "occupancy": {
                "series": occupancy,
                "final": occupancy[-1] if occupancy else 0,
                "window_median": window_median(occupancy, window_start, window_end),
            },
            "diversity": diversity_at_budget_fractions(archive, genomes, budget),
            "discard_reasons": discard_reasons(archive, budget),
            "training_work": training_work(archive, budget),
        }
        if agreement_mode is not None:
            other = replay_speciation(
                genomes,
                species_threshold=(
                    species_threshold
                    if agreement_threshold is None
                    else agreement_threshold
                ),
                circuit_distance=agreement_mode,
                max_population_size=max_population_size,
                max_species_size=max_species_size,
                w_encoder=w_encoder,
                w_circuit=w_circuit,
                w_decoder=w_decoder,
            )
            report["species_agreement"] = species_agreement(
                replay["assignments"],
                other["assignments"],
                [genome_number for _ins, genome_number, _genome in genomes],
            )
        if score:
            report["held_out"] = score_finalist(
                archive,
                finalist,
                data_dir=data_dir,
                download=download,
                rl_episodes=rl_episodes,
            )
        return report
    finally:
        archive.close()
