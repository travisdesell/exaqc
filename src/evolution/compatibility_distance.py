"""Euclidean speciation distance.

Encoder and decoder are separate Euclidean terms. The circuit term is a
Euclidean comparison of aligned innovation coordinates: a presence bit per
gate in the structure vector, and, in the weights vector, stored angles
compared on each parameter's period. Parameter-free gates do not enter the
weights vector.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Protocol

#: One enabled innovation: angle records ``(name, value, period)``, or ``None``
#: when the gate has no parameters. Parameter-free gates count only in the
#: structure vector.
CircuitCoordinates = dict[int, list[tuple[str, float, float]] | None]

#: Which circuit vector :func:`euclidean_distance` compares.
CircuitDistanceMode = Literal["structure", "weights", "both"]


def _as_float(value: object, description: str) -> float:
    """Returns ``value`` as a finite float.

    Args:
        value: A real number or a scalar tensor.
        description: What ``value`` is, used in the error message.

    Returns:
        ``value`` as a finite float.

    Raises:
        ValueError: If ``value`` is not a finite real number.
    """

    if isinstance(value, bool):
        raise ValueError(f"{description} {value!r} is not a real number")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        detach = getattr(value, "detach", None)
        if not callable(detach):
            raise ValueError(f"{description} {value!r} is not a real number")
        tensor = detach()
        numel = getattr(tensor, "numel", None)
        if not callable(numel) or numel() != 1:
            raise ValueError(f"{description} {value!r} is not a real number")
        number = float(tensor.reshape(-1)[0].item())
    if not math.isfinite(number):
        raise ValueError(f"{description} {value!r} is not a finite real number")
    return number


def _require_coefficient(name: str, value: float) -> None:
    """Rejects a coefficient that is not a finite non-negative number.

    Args:
        name: The coefficient's name, used in the error message.
        value: The coefficient to check.

    Returns:
        None.

    Raises:
        ValueError: If ``value`` is not a finite number greater than or equal
            to zero.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")


def classical_parameter_distance(
    weights_a: Sequence[float], weights_b: Sequence[float]
) -> float:
    """Returns the Euclidean distance between two classical parameter vectors.

    Args:
        weights_a: One stage's trainable parameters, in a fixed order.
        weights_b: The same coordinates of the second genome.

    Returns:
        The Euclidean length of the coordinate-wise differences. Two empty
        vectors have distance zero.

    Raises:
        ValueError: If the vectors have different lengths, or a value is not a
            finite real number.
    """

    if len(weights_a) != len(weights_b):
        raise ValueError(
            "classical parameter counts differ: "
            f"{len(weights_a)} vs {len(weights_b)}"
        )
    total = 0.0
    for left, right in zip(weights_a, weights_b):
        delta = _as_float(left, "classical parameter") - _as_float(
            right, "classical parameter"
        )
        total += delta**2
    return math.sqrt(total)


class EuclideanGenome(Protocol):
    """The genome fields :func:`euclidean_distance` reads."""

    def enabled_circuit_coordinates(self) -> CircuitCoordinates:
        """Returns enabled innovations as angle records or a presence marker."""

    def encoder_parameters(self) -> list[float]:
        """Returns trainable encoder parameters."""

    def decoder_parameters(self) -> list[float]:
        """Returns trainable decoder parameters."""


def _shortest_gap(left: float, right: float, period: float) -> float:
    """Returns the absolute shortest step between two angles of period ``period``.

    Args:
        left: The first angle, in radians.
        right: The second angle, in radians.
        period: The parameter's period. Must be a positive finite number.

    Returns:
        The absolute value of ``W_period(right - left)``, in ``[0, period / 2]``.

    Raises:
        ValueError: If ``period`` is not a positive finite number, or either
            angle is not a finite real number.
    """

    if not math.isfinite(period) or period <= 0.0:
        raise ValueError(f"period {period!r} is not a positive finite number")
    delta = _as_float(right, "angle") - _as_float(left, "angle")
    half = period / 2.0
    wrapped = math.remainder(delta, period)
    if wrapped == half:
        wrapped = -half
    return abs(wrapped)


def _angle_gap_squared(
    left: list[tuple[str, float, float]],
    right: list[tuple[str, float, float]],
    innovation: int,
) -> float:
    """Returns the summed squared shortest steps of one shared parameterized gate.

    Args:
        left: ``(name, value, period)`` records of the first genome.
        right: The same records of the second genome.
        innovation: Innovation number, used in the error message.

    Returns:
        The sum of squared shortest steps, one per parameter.

    Raises:
        ValueError: If the names, counts, or periods differ.
    """

    if len(left) != len(right):
        raise ValueError(
            f"innovation {innovation} has {len(left)} parameters on one "
            f"genome and {len(right)} on the other"
        )
    total = 0.0
    for (left_name, left_value, left_period), (
        right_name,
        right_value,
        right_period,
    ) in zip(left, right):
        if left_name != right_name or left_period != right_period:
            raise ValueError(
                f"innovation {innovation} parameters differ: "
                f"{left_name} period {left_period} vs {right_name} period {right_period}"
            )
        total += _shortest_gap(left_value, right_value, left_period) ** 2
    return total


def _absent_gap_squared(
    present: list[tuple[str, float, float]] | None,
) -> float:
    """Returns the squared gap when the other genome lacks this innovation.

    Args:
        present: The present genome's records, or ``None`` for a parameter-free
            gate.

    Returns:
        ``0`` for a parameter-free gate. For a parameterized gate, the sum of
        squared shortest steps from each stored angle to ``0``.
    """

    if present is None:
        return 0.0
    total = 0.0
    for _name, value, period in present:
        total += _shortest_gap(value, 0.0, period) ** 2
    return total


def _circuit_squared_gaps(
    left: CircuitCoordinates, right: CircuitCoordinates
) -> tuple[float, float]:
    """Returns the summed squared structure and weight gaps.

    Args:
        left: Enabled coordinates of the first genome.
        right: Enabled coordinates of the second genome.

    Returns:
        ``(structure_squared, weights_squared)``. A gate enabled on both sides
        adds nothing to the structure sum. A parameter-free gate enabled on
        only one side adds ``1`` to the structure sum and nothing to the
        weights sum.

    Raises:
        ValueError: If the same innovation is parameterized on one genome and
            parameter-free on the other, or the angle records disagree.
    """

    structure = 0.0
    weights = 0.0
    for innovation in set(left) | set(right):
        has_left = innovation in left
        has_right = innovation in right
        if has_left != has_right:
            structure += 1.0
        if has_left and has_right:
            left_angles = left[innovation]
            right_angles = right[innovation]
            if (left_angles is None) != (right_angles is None):
                raise ValueError(
                    f"innovation {innovation} is parameterized on one genome "
                    "and parameter-free on the other"
                )
            if left_angles is not None and right_angles is not None:
                weights += _angle_gap_squared(left_angles, right_angles, innovation)
            continue
        present = left[innovation] if has_left else right[innovation]
        weights += _absent_gap_squared(present)
    return structure, weights


def circuit_vector_distance(
    left: CircuitCoordinates,
    right: CircuitCoordinates,
    mode: CircuitDistanceMode,
) -> float:
    """Returns the circuit distance for ``mode``.

    Args:
        left: Enabled coordinates of the first genome.
        right: Enabled coordinates of the second genome.
        mode: ``"structure"``, ``"weights"``, or ``"both"``.

    Returns:
        ``||S||`` , ``||W||``, or ``sqrt(||S||^2 + ||W||^2)``.

    Raises:
        ValueError: If ``mode`` is unknown, or the coordinates cannot be aligned.
    """

    if mode not in ("structure", "weights", "both"):
        raise ValueError(
            f"circuit distance {mode!r} is not 'structure', 'weights', or 'both'"
        )
    structure, weights = _circuit_squared_gaps(left, right)
    if mode == "structure":
        return math.sqrt(structure)
    if mode == "weights":
        return math.sqrt(weights)
    return math.sqrt(structure + weights)


def _block_weights(w_encoder: float, w_circuit: float, w_decoder: float) -> None:
    """Rejects block weights that are not finite, non-negative, and sum to 1.

    Args:
        w_encoder: Weight on the encoder distance.
        w_circuit: Weight on the circuit distance.
        w_decoder: Weight on the decoder distance.

    Returns:
        None.

    Raises:
        ValueError: If a weight is not a finite non-negative number, or the
            three do not sum to 1.
    """

    _require_coefficient("w_encoder", w_encoder)
    _require_coefficient("w_circuit", w_circuit)
    _require_coefficient("w_decoder", w_decoder)
    total = float(w_encoder) + float(w_circuit) + float(w_decoder)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "w_encoder, w_circuit, and w_decoder must sum to 1, " f"not {total}"
        )


def euclidean_distance(
    genome_a: EuclideanGenome,
    genome_b: EuclideanGenome,
    circuit_distance: CircuitDistanceMode = "both",
    w_encoder: float = 1.0 / 3.0,
    w_circuit: float = 1.0 / 3.0,
    w_decoder: float = 1.0 / 3.0,
) -> float:
    """Returns the Euclidean distance between two genomes.

    ``structure`` ignores the passed weights and returns the structure
    distance alone. ``weights`` and ``both`` use

    ``w_encoder * ||E|| + w_circuit * d_circuit + w_decoder * ||D||``

    with the three weights summing to 1.

    Args:
        genome_a: The first genome.
        genome_b: The second genome.
        circuit_distance: Which circuit vector to compare.
        w_encoder: Non-negative weight on the encoder distance.
        w_circuit: Non-negative weight on the circuit distance.
        w_decoder: Non-negative weight on the decoder distance.

    Returns:
        The distance. For ``structure``, this is ``||S_a - S_b||``.

    Raises:
        ValueError: If a weight is invalid, the weights do not sum to 1, or a
            circuit coordinate cannot be compared.
    """

    if circuit_distance == "structure":
        return circuit_vector_distance(
            genome_a.enabled_circuit_coordinates(),
            genome_b.enabled_circuit_coordinates(),
            "structure",
        )
    _block_weights(w_encoder, w_circuit, w_decoder)
    circuit = circuit_vector_distance(
        genome_a.enabled_circuit_coordinates(),
        genome_b.enabled_circuit_coordinates(),
        circuit_distance,
    )
    encoder = classical_parameter_distance(
        genome_a.encoder_parameters(), genome_b.encoder_parameters()
    )
    decoder = classical_parameter_distance(
        genome_a.decoder_parameters(), genome_b.decoder_parameters()
    )
    return (
        float(w_encoder) * encoder
        + float(w_circuit) * circuit
        + float(w_decoder) * decoder
    )
