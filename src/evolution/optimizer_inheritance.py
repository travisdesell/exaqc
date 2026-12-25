"""Synchronized Adam-state checkpoints and the transfer rules for offspring.

Lamarckian inheritance with Adam state keeps the first moment, second moment,
and step count from the same training step as the selected weights. After
variation, only eligible tensors keep that state. This module is the paper's
specification of those rules.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from src.circuits.circuit import CircuitGenome
from src.evolution.checkpoint_snapshots import tensor_to_list

#: Hyperparameter value that turns Adam-state inheritance on.
ADAM_INHERITANCE: str = "adam"
#: Default: every child starts with a fresh optimizer.
FRESH_INHERITANCE: str = "fresh"
OPTIMIZER_INHERITANCE_CHOICES: tuple[str, ...] = (FRESH_INHERITANCE, ADAM_INHERITANCE)

STATE_VARIANT_FULL: str = "full"
STATE_VARIANT_RESET_STEP: str = "reset_step"
STATE_VARIANT_SECOND_MOMENT: str = "second_moment"
STATE_VARIANT_CHOICES: tuple[str, ...] = (
    STATE_VARIANT_FULL,
    STATE_VARIANT_RESET_STEP,
    STATE_VARIANT_SECOND_MOMENT,
)


def require_optimizer_inheritance(mode: str, inheritance_mode: str) -> str:
    """Returns ``mode`` when it is a legal optimizer-inheritance setting.

    Args:
        mode: ``fresh`` or ``adam``.
        inheritance_mode: The weight-inheritance mode of the same run.

    Returns:
        ``mode``, unchanged.

    Raises:
        ValueError: If ``mode`` is unknown, or if ``adam`` is paired with a
            weight mode other than Lamarckian.
    """

    if mode not in OPTIMIZER_INHERITANCE_CHOICES:
        raise ValueError(
            f"optimizer_inheritance must be one of "
            f"{', '.join(OPTIMIZER_INHERITANCE_CHOICES)}, but found {mode!r}"
        )
    if mode == ADAM_INHERITANCE and inheritance_mode != "lamarckian":
        raise ValueError(
            "optimizer_inheritance 'adam' is valid only with "
            "inheritance_mode 'lamarckian'"
        )
    return mode


def require_rl_optimizer_inheritance(mode: str, entry_point: str) -> str:
    """Returns ``mode`` when a non-RL entry point may use it.

    Classification and teacher share the search parser, but only the RL
    trainer loads inherited Adam state. Those entry points therefore accept
    the default ``fresh`` setting and reject ``adam``.

    Args:
        mode: ``fresh`` or ``adam``.
        entry_point: The module name reported in the error.

    Returns:
        ``mode``, unchanged.

    Raises:
        ValueError: If ``mode`` is unknown, or if it is ``adam``.
    """

    if mode not in OPTIMIZER_INHERITANCE_CHOICES:
        raise ValueError(
            f"optimizer_inheritance must be one of "
            f"{', '.join(OPTIMIZER_INHERITANCE_CHOICES)}, but found {mode!r}"
        )
    if mode == ADAM_INHERITANCE:
        raise ValueError(
            f"{entry_point} does not load inherited Adam state; "
            "--optimizer_inheritance adam is supported only by "
            "reinforcement_learning"
        )
    return mode


def named_trainable_parameters(genome: CircuitGenome) -> list[tuple[str, Tensor]]:
    """Returns the hybrid model's named parameters in optimizer order.

    Args:
        genome: An initialized genome.

    Returns:
        ``(name, parameter)`` pairs matching ``genome.parameters()``.
    """

    if getattr(genome, "hybrid_model", None) is None:
        genome.initialize_model()
    return list(genome.hybrid_model.named_parameters())


def compatibility_key(
    genome: CircuitGenome, hp: SimpleNamespace | None = None
) -> dict[str, Any]:
    """Builds the versioned key that decides whether Adam state may transfer.

    Args:
        genome: The genome whose structure the key describes.
        hp: Optional resolved hyperparameters. Learning rate and optimizer
            type are recorded when present.

    Returns:
        A JSON-friendly schema fingerprint: backend, wires, gate identity,
        enabled flags, parameter names and periods, classical stages, and
        optimizer settings. Angle values are omitted so a weight-only edit
        does not change the key.
    """

    gates = []
    for gate in genome.gates:
        gates.append(
            {
                "innovation_number": gate.innovation_number,
                "method_name": gate.method_name,
                "qubits": [list(qubit) for qubit in gate.qubits],
                "enabled": bool(gate.enabled),
                "parameter_names": list(gate.parameters),
                "periods": {
                    name: gate.specs.get_parameter_period(name)
                    for name in gate.parameters
                },
            }
        )
    key: dict[str, Any] = {
        "version": 1,
        "backend": genome.target,
        "input_qubits": [list(qubit) for qubit in genome.input_qubits],
        "output_qubits": [list(qubit) for qubit in genome.output_qubits],
        "gates": gates,
        "encoder": None if genome.encoder is None else type(genome.encoder).__name__,
        "decoder": None if genome.decoder is None else type(genome.decoder).__name__,
        "optimizer": "Adam",
        "learning_rate": None if hp is None else float(hp.learning_rate),
        "weight_decay": 0.0,
    }
    return key


def active_angle_signature(genome: CircuitGenome) -> list[tuple[Any, ...]]:
    """Returns the ordered active-angle identity of the packed quantum tensor.

    PennyLane packs every stored angle, including disabled gates. Qiskit packs
    only enabled gates. The signature follows that backend's packing so a
    change in the ordered active set resets the quantum state.

    Args:
        genome: The genome whose gates are read.

    Returns:
        One tuple per packed angle: innovation number, parameter name, enabled
        flag, and value.
    """

    signature: list[tuple[Any, ...]] = []
    for gate in genome.gates:
        if genome.target != "pennylane" and not gate.enabled:
            continue
        for name, value in gate.parameters.items():
            signature.append(
                (
                    gate.innovation_number,
                    name,
                    bool(gate.enabled),
                    float(value),
                )
            )
    return signature


def classical_tensor_map(genome: CircuitGenome) -> dict[str, dict[str, Any]]:
    """Returns encoder and decoder tensors with shape and values.

    Args:
        genome: The genome whose classical stages are read.

    Returns:
        A mapping from parameter name to ``shape`` and ``values``. Empty when
        the genome has no classical stage.
    """

    if getattr(genome, "hybrid_model", None) is None:
        genome.initialize_model()
    tensors: dict[str, dict[str, Any]] = {}
    for name, parameter in genome.hybrid_model.named_parameters():
        if name.startswith("quantum_layer"):
            continue
        tensors[name] = {
            "shape": list(parameter.shape),
            "values": tensor_to_list(parameter.data),
        }
    return tensors


def serialize_optimizer_checkpoint(
    genome: CircuitGenome,
    optimizer_state: dict[str, Any],
    hp: SimpleNamespace | None = None,
) -> dict[str, Any]:
    """Serializes a synchronized Adam checkpoint for the archive.

    Args:
        genome: The genome whose selected weights the state belongs to.
        optimizer_state: A snapshot from the trainer, keyed by optimizer
            parameter index.
        hp: Optional hyperparameters recorded in the compatibility key.

    Returns:
        A JSON-friendly checkpoint with named tensors, moments, and the
        compatibility key. Tensors Adam never updated are omitted rather than
        written as zeros.
    """

    named = named_trainable_parameters(genome)
    tensors: dict[str, Any] = {}
    raw_state = optimizer_state.get("state", {})
    for index, (name, parameter) in enumerate(named):
        entry = raw_state.get(index, raw_state.get(str(index), {}))
        # A tensor Adam never updated has no moments. Writing zeros would
        # manufacture history the parent never had.
        if not _entry_has_moments(entry):
            continue
        tensors[name] = {
            "shape": list(parameter.shape),
            "step": _step_value(entry.get("step")),
            "exp_avg": _tensor_payload(entry["exp_avg"]),
            "exp_avg_sq": _tensor_payload(entry["exp_avg_sq"]),
        }
    return {
        "compatibility_key": compatibility_key(genome, hp),
        "active_angles": [list(item) for item in active_angle_signature(genome)],
        "classical_tensors": classical_tensor_map(genome),
        "tensors": tensors,
        "param_groups": copy.deepcopy(optimizer_state.get("param_groups", [])),
    }


def _entry_has_moments(entry: Any) -> bool:
    """Returns whether an Adam state entry holds both moment tensors.

    Args:
        entry: One optimizer-state mapping, or a missing value.

    Returns:
        True when ``exp_avg`` and ``exp_avg_sq`` are both present.
    """

    return (
        isinstance(entry, dict)
        and entry.get("exp_avg") is not None
        and entry.get("exp_avg_sq") is not None
    )


def _step_value(step: Any) -> int:
    """Returns an Adam step count as an int.

    Args:
        step: A tensor, int, or missing value.

    Returns:
        The step count, or 0 when missing.
    """

    if step is None:
        return 0
    if torch.is_tensor(step):
        return int(step.item())
    return int(step)


def _tensor_payload(value: Tensor) -> dict[str, Any]:
    """Serializes a stored moment tensor.

    Args:
        value: The stored moment.

    Returns:
        ``shape`` and ``values``.
    """

    return {"shape": list(value.shape), "values": tensor_to_list(value)}


def validate_tensor_state(payload: dict[str, Any], shape: list[int]) -> str | None:
    """Returns a reset reason when a stored tensor state is unusable.

    Args:
        payload: One tensor's serialized moments.
        shape: The child's expected shape.

    Returns:
        ``None`` when the state is eligible, otherwise a short reason.
    """

    if payload.get("missing"):
        return "missing_state"
    if list(payload.get("shape") or []) != list(shape):
        return "shape_mismatch"
    if payload.get("step") is None:
        return "missing_step"
    for key in ("exp_avg", "exp_avg_sq"):
        moment = payload.get(key) or {}
        values = moment.get("values")
        if not isinstance(values, list) or not values:
            return "missing_moment"
        tensor = torch.tensor(values, dtype=torch.float32)
        if not bool(torch.isfinite(tensor).all()):
            return "nonfinite_moment"
        if key == "exp_avg_sq" and bool((tensor < 0).any()):
            return "negative_second_moment"
    if int(payload.get("step", 0)) < 0:
        return "negative_step"
    return None


def transfer_optimizer_state(
    parent: CircuitGenome,
    child: CircuitGenome,
    parent_checkpoint: dict[str, Any] | None,
    generated_by: list[str] | None = None,
    crossover: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Applies the paper's transfer rules to a child's inherited Adam state.

    Args:
        parent: The parent whose selected checkpoint the state belongs to.
            For crossover this is the reference parent; the conservative rule
            still resets every tensor.
        child: The child after variation.
        parent_checkpoint: The parent's serialized optimizer checkpoint, or
            ``None`` when the parent has none.
        generated_by: The operators that produced ``child``.
        crossover: True when ``child`` was produced by recombination.

    Returns:
        The child's eligible checkpoint, or ``None`` when every tensor is
        reset, and a report of transferred tensors and reset reasons.
    """

    report: dict[str, Any] = {
        "transferred": [],
        "reset": {},
        "exposed_to_edit": [],
    }
    if parent_checkpoint is None:
        report["reset"]["*"] = "missing_state"
        return None, report
    if crossover:
        report["reset"]["*"] = "crossover"
        return None, report

    if getattr(child, "hybrid_model", None) is None:
        child.initialize_model()
    parent_key = parent_checkpoint.get("compatibility_key")
    child_key = compatibility_key(child)
    if parent_key != child_key:
        report["reset"]["*"] = "schema_mismatch"
        return None, report
    parent_angles = [
        tuple(item) for item in parent_checkpoint.get("active_angles") or []
    ]
    child_angles = active_angle_signature(child)
    quantum_changed = parent_angles != child_angles
    parent_classical = parent_checkpoint.get("classical_tensors") or {}
    child_classical = classical_tensor_map(child)
    operators = list(generated_by or [])
    clone_only = operators == ["clone"] or operators == []

    child_checkpoint = {
        "compatibility_key": child_key,
        "active_angles": [list(item) for item in child_angles],
        "classical_tensors": child_classical,
        "tensors": {},
        "param_groups": copy.deepcopy(parent_checkpoint.get("param_groups") or []),
    }
    parent_tensors = parent_checkpoint.get("tensors") or {}
    named = named_trainable_parameters(child)
    any_transferred = False

    for name, parameter in named:
        payload = parent_tensors.get(name)
        if payload is None:
            report["reset"][name] = "missing_state"
            continue
        reason = validate_tensor_state(payload, list(parameter.shape))
        if reason is not None:
            report["reset"][name] = reason
            continue
        if name.startswith("quantum_layer"):
            if quantum_changed:
                report["reset"][name] = "quantum_tensor_changed"
                continue
        else:
            classical_name = name
            parent_tensor = parent_classical.get(classical_name)
            child_tensor = child_classical.get(classical_name)
            if parent_tensor is None or child_tensor is None:
                report["reset"][name] = "missing_classical_tensor"
                continue
            if parent_tensor.get("shape") != child_tensor.get("shape"):
                report["reset"][name] = "shape_mismatch"
                continue
            if parent_tensor.get("values") != child_tensor.get("values"):
                report["reset"][name] = "classical_values_changed"
                continue
            if not clone_only:
                report["exposed_to_edit"].append(name)
        child_checkpoint["tensors"][name] = copy.deepcopy(payload)
        report["transferred"].append(name)
        any_transferred = True

    if not any_transferred:
        return None, report
    return child_checkpoint, report


def apply_state_variant(checkpoint: dict[str, Any], variant: str) -> dict[str, Any]:
    """Returns a copy of ``checkpoint`` with the requested state variant.

    Args:
        checkpoint: A serialized optimizer checkpoint.
        variant: ``full``, ``reset_step``, or ``second_moment``.

    Returns:
        A new checkpoint. ``reset_step`` zeros every step count.
        ``second_moment`` zeros the first moment and keeps the step count.

    Raises:
        ValueError: If ``variant`` is unknown.
    """

    if variant not in STATE_VARIANT_CHOICES:
        raise ValueError(
            f"optimizer_state_variant must be one of "
            f"{', '.join(STATE_VARIANT_CHOICES)}, but found {variant!r}"
        )
    varied = copy.deepcopy(checkpoint)
    if variant == STATE_VARIANT_FULL:
        return varied
    for payload in varied.get("tensors", {}).values():
        if variant == STATE_VARIANT_RESET_STEP:
            payload["step"] = 0
        elif variant == STATE_VARIANT_SECOND_MOMENT:
            zeros = [0.0] * len(payload["exp_avg"]["values"])
            payload["exp_avg"]["values"] = zeros
    return varied


def apply_inherited_state(
    genome: CircuitGenome,
    optimizer: torch.optim.Optimizer,
    checkpoint: dict[str, Any],
    hp: SimpleNamespace,
) -> None:
    """Loads eligible named Adam state onto a fresh optimizer.

    Args:
        genome: The child whose parameters the optimizer owns.
        optimizer: Fresh Adam over ``genome.parameters()``.
        checkpoint: The transferred checkpoint, possibly after a state variant.
        hp: Resolved hyperparameters, including ``optimizer_state_variant``.

    Returns:
        None. Mutates ``optimizer``. Tensors with missing or invalid state stay
        at Adam's fresh defaults.
    """

    variant = getattr(hp, "optimizer_state_variant", STATE_VARIANT_FULL)
    checkpoint = apply_state_variant(checkpoint, variant)
    named = named_trainable_parameters(genome)
    tensors = checkpoint.get("tensors") or {}
    for name, parameter in named:
        payload = tensors.get(name)
        if payload is None:
            continue
        reason = validate_tensor_state(payload, list(parameter.shape))
        if reason is not None:
            continue
        state = optimizer.state[parameter]
        state["step"] = torch.tensor(float(payload.get("step", 0)))
        state["exp_avg"] = torch.tensor(
            payload["exp_avg"]["values"], dtype=parameter.dtype
        ).reshape(parameter.shape)
        state["exp_avg_sq"] = torch.tensor(
            payload["exp_avg_sq"]["values"], dtype=parameter.dtype
        ).reshape(parameter.shape)


def provenance_map(parent: CircuitGenome, child: CircuitGenome) -> dict[str, Any]:
    """Compares a parent and child for the transfer rules.

    Args:
        parent: The genome before variation.
        child: The genome after variation.

    Returns:
        Whether the quantum signature changed, and which classical tensors
        kept their shape and values.
    """

    parent_classical = classical_tensor_map(parent)
    child_classical = classical_tensor_map(child)
    unchanged = [
        name
        for name, payload in child_classical.items()
        if parent_classical.get(name) == payload
    ]
    return {
        "quantum_changed": active_angle_signature(parent)
        != active_angle_signature(child),
        "unchanged_classical": unchanged,
    }
