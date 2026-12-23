"""Birth, last, and selected checkpoint snapshots, and the child's P/B/T/K scores.

The RL trainer restores the selected weights and discards the birth and last
checkpoints. This module serializes those three weight sets so a later re-score
can evaluate them on fresh seeds, and it records the four scores the inheritance
study compares: the parent's selection score ``P``, the child's birth score
``B``, the last checkpoint's score ``T``, and the selected checkpoint's score
``K``.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import Tensor

from src.circuits.circuit import CircuitGenome
from src.evolution.learning_inheritance import clone_complete_genome

#: Sidecar keys carried on a genome between evaluation and archive insertion.
BIRTH_CHECKPOINT_KEY: str = "birth_checkpoint"
LAST_CHECKPOINT_KEY: str = "last_checkpoint"
OPTIMIZER_STATE_KEY: str = "optimizer_state"

#: Metadata keys for the four child scores and their differences.
PARENT_SCORE_KEY: str = "parent_score"
BIRTH_SCORE_KEY: str = "birth_score"
LAST_SCORE_KEY: str = "last_score"
SELECTED_SCORE_KEY: str = "selected_score"


def tensor_to_list(tensor: Tensor) -> list[float]:
    """Returns a tensor as a flat list of Python floats.

    Args:
        tensor: The tensor to serialize.

    Returns:
        The tensor's values in row-major order.
    """

    return [float(value) for value in tensor.detach().cpu().reshape(-1).tolist()]


def state_dict_to_json(state_dict: dict[str, Tensor]) -> dict[str, Any]:
    """Serializes a hybrid-model state dict to JSON-friendly lists.

    Args:
        state_dict: A mapping from parameter name to tensor, as returned by
            :meth:`~src.circuits.circuit.CircuitGenome.clone_state_dict`.

    Returns:
        A dict with each tensor stored as ``{"shape": [...], "values": [...]}``.
    """

    serialized: dict[str, Any] = {}
    for name, tensor in state_dict.items():
        serialized[name] = {
            "shape": list(tensor.shape),
            "values": tensor_to_list(tensor),
        }
    return serialized


def state_dict_from_json(serialized: dict[str, Any]) -> dict[str, Tensor]:
    """Rebuilds a state dict from :func:`state_dict_to_json`.

    Args:
        serialized: The JSON-friendly mapping.

    Returns:
        A mapping from parameter name to a CPU tensor.
    """

    restored: dict[str, Tensor] = {}
    for name, payload in serialized.items():
        shape = tuple(int(size) for size in payload["shape"])
        restored[name] = torch.tensor(payload["values"], dtype=torch.float32).reshape(
            shape
        )
    return restored


def genome_dict_with_state(
    genome: CircuitGenome, state_dict: dict[str, Tensor]
) -> dict[str, Any]:
    """Serializes ``genome`` after restoring ``state_dict`` onto a clone.

    Args:
        genome: The evaluated genome, whose structure and metadata are copied.
        state_dict: The weights to write onto the clone before serialization.

    Returns:
        A ``CircuitGenome.to_dict`` payload whose parameters are ``state_dict``.
    """

    clone = clone_complete_genome(genome)
    clone.initialize_model()
    clone.set_state_dict(state_dict)
    serialized = clone.to_dict()
    serialized["metadata"] = copy.deepcopy(genome.metadata)
    serialized["fitness"] = copy.deepcopy(genome.fitness)
    return serialized


def attach_checkpoint_sidecars(genome: CircuitGenome) -> None:
    """Serializes trainer weight snapshots onto ``genome.sidecars``.

    Reads ``genome.checkpoint_states``, which the RL trainer sets to the birth,
    last, and selected state dicts. Missing snapshots are left unset.

    Args:
        genome: The genome that was trained. Baldwinian evaluation passes the
            trained phenotype.

    Returns:
        None. Sets ``genome.sidecars`` entries for any snapshot the trainer
        recorded.
    """

    states = getattr(genome, "checkpoint_states", None)
    if not isinstance(states, dict):
        return
    sidecars = dict(getattr(genome, "sidecars", {}) or {})
    birth = states.get("birth")
    last = states.get("last")
    if isinstance(birth, dict):
        sidecars[BIRTH_CHECKPOINT_KEY] = genome_dict_with_state(genome, birth)
        sidecars[BIRTH_CHECKPOINT_KEY]["metadata"]["checkpoint_role"] = "birth"
    if isinstance(last, dict):
        sidecars[LAST_CHECKPOINT_KEY] = genome_dict_with_state(genome, last)
        sidecars[LAST_CHECKPOINT_KEY]["metadata"]["checkpoint_role"] = "last"
    genome.sidecars = sidecars


def copy_sidecars(source: CircuitGenome, target: CircuitGenome) -> None:
    """Copies evaluation sidecars from ``source`` onto ``target``.

    Args:
        source: The genome that holds the sidecars, typically a trained
            phenotype.
        target: The genome the search will insert.

    Returns:
        None. Sets ``target.sidecars`` to a deep copy of ``source.sidecars``.
    """

    target.sidecars = copy.deepcopy(getattr(source, "sidecars", {}) or {})
    if hasattr(source, "checkpoint_states"):
        target.checkpoint_states = source.checkpoint_states
    if hasattr(source, "optimizer_checkpoint"):
        target.optimizer_checkpoint = copy.deepcopy(source.optimizer_checkpoint)


def score_from_fitness(fitness: dict[str, Any] | None) -> float | None:
    """Returns the scalar selection score stored in a fitness dict.

    Prefers ``target_metric``, then ``eval_return_mean``.

    Args:
        fitness: A genome fitness dict, or ``None``.

    Returns:
        The score, or ``None`` when neither key is present.
    """

    if not isinstance(fitness, dict):
        return None
    if "target_metric" in fitness and fitness["target_metric"] is not None:
        return float(fitness["target_metric"])
    if "eval_return_mean" in fitness and fitness["eval_return_mean"] is not None:
        return float(fitness["eval_return_mean"])
    return None


def score_from_metrics(metrics: dict[str, Any] | None) -> float | None:
    """Returns the evaluation return stored in a metrics dict.

    Args:
        metrics: An evaluation-metrics dict, or ``None``.

    Returns:
        ``return_mean`` when present, otherwise ``None``.
    """

    if not isinstance(metrics, dict) or metrics.get("return_mean") is None:
        return None
    return float(metrics["return_mean"])


def stamp_parent_scores(
    child: CircuitGenome, parents: list[CircuitGenome]
) -> None:
    """Records each parent's selection and birth scores on ``child``.

    The reference parent is the one with the highest selection score. Under
    Baldwinian inheritance that selection score is the trained copy's score,
    which is the fitness the population ranks. The parent's birth-parameter
    score is stored separately so variation can be measured against birth
    weights.

    Args:
        child: The newly generated genome.
        parents: The parents used to produce ``child``. Empty for the initial
            population.

    Returns:
        None. Sets ``parent_selection_scores``, ``parent_birth_scores``,
        ``reference_parent``, and ``parent_score`` on ``child.metadata``.
    """

    selection_scores: list[float | None] = []
    birth_scores: list[float | None] = []
    for parent in parents:
        selection_scores.append(score_from_fitness(parent.fitness))
        initial = parent.metadata.get("initial_fitness")
        birth_scores.append(
            score_from_fitness(initial if isinstance(initial, dict) else None)
        )
    child.metadata["parent_selection_scores"] = selection_scores
    child.metadata["parent_birth_scores"] = birth_scores
    ranked = [
        (score, parent.genome_number)
        for score, parent in zip(selection_scores, parents)
        if score is not None
    ]
    if not ranked:
        child.metadata["reference_parent"] = None
        child.metadata[PARENT_SCORE_KEY] = None
        return
    best_score, best_number = max(ranked, key=lambda item: item[0])
    child.metadata["reference_parent"] = best_number
    child.metadata[PARENT_SCORE_KEY] = best_score


def stamp_child_scores(genome: CircuitGenome) -> None:
    """Records ``B``, ``T``, ``K`` and the study's score differences.

    ``B`` is the episode-0 evaluation, ``T`` the last evaluation before the
    trainer restored the selected checkpoint, and ``K`` the selected
    checkpoint's score. ``P`` is left as :func:`stamp_parent_scores` wrote it.

    Args:
        genome: The evaluated genome. Baldwinian evaluation stamps the
            heritable genome after the learned records have been transferred.

    Returns:
        None. Sets the score keys and ``local_gain``, ``variation_change``,
        and ``parent_change`` on ``genome.metadata``.
    """

    birth = score_from_fitness(genome.metadata.get("initial_fitness"))
    if birth is None:
        birth = score_from_metrics(genome.metadata.get("initial_validation_metrics"))
    evaluations = genome.metadata.get("evaluation_episode_metrics") or []
    last = None
    if evaluations:
        last = score_from_metrics(evaluations[-1])
    selected = score_from_fitness(genome.fitness)
    if selected is None:
        selected = score_from_metrics(genome.metadata.get("best_validation_metrics"))

    genome.metadata[BIRTH_SCORE_KEY] = birth
    genome.metadata[LAST_SCORE_KEY] = last
    genome.metadata[SELECTED_SCORE_KEY] = selected

    parent = genome.metadata.get(PARENT_SCORE_KEY)
    genome.metadata["local_gain"] = (
        None if selected is None or birth is None else selected - birth
    )
    genome.metadata["variation_change"] = (
        None if birth is None or parent is None else birth - float(parent)
    )
    genome.metadata["parent_change"] = (
        None if selected is None or parent is None else selected - float(parent)
    )


def block_parameter_change(
    birth_state: dict[str, Tensor], selected_state: dict[str, Tensor]
) -> dict[str, float]:
    """Returns the L2 change from birth weights to selected weights, by block.

    Args:
        birth_state: The hybrid-model state at birth.
        selected_state: The hybrid-model state of the selected checkpoint.

    Returns:
        ``encoder``, ``circuit``, ``decoder``, and ``total`` L2 distances.
        A block missing from either state contributes ``0``.
    """

    totals = {"encoder": 0.0, "circuit": 0.0, "decoder": 0.0}
    for name, birth_tensor in birth_state.items():
        selected_tensor = selected_state.get(name)
        if selected_tensor is None:
            continue
        delta = (selected_tensor.detach().cpu() - birth_tensor.detach().cpu()).reshape(
            -1
        )
        distance = float(torch.linalg.vector_norm(delta).item())
        if name.startswith("encoder"):
            totals["encoder"] += distance * distance
        elif name.startswith("quantum_layer"):
            totals["circuit"] += distance * distance
        elif name.startswith("decoder"):
            totals["decoder"] += distance * distance
    blocked = {key: value**0.5 for key, value in totals.items()}
    blocked["total"] = (
        blocked["encoder"] ** 2 + blocked["circuit"] ** 2 + blocked["decoder"] ** 2
    ) ** 0.5
    return blocked


def block_gradient_norms(genome: CircuitGenome) -> dict[str, float]:
    """Returns the L2 gradient norm of each hybrid-model block.

    Args:
        genome: An initialized genome whose parameters may hold gradients.

    Returns:
        ``encoder``, ``circuit``, and ``decoder`` gradient norms. A parameter
        with no gradient contributes ``0``.
    """

    totals = {"encoder": 0.0, "circuit": 0.0, "decoder": 0.0}
    if genome.hybrid_model is None:
        return totals
    for name, parameter in genome.hybrid_model.named_parameters():
        if parameter.grad is None:
            continue
        squared = float(torch.linalg.vector_norm(parameter.grad.detach()).item()) ** 2
        if name.startswith("encoder"):
            totals["encoder"] += squared
        elif name.startswith("quantum_layer"):
            totals["circuit"] += squared
        elif name.startswith("decoder"):
            totals["decoder"] += squared
    return {key: value**0.5 for key, value in totals.items()}
