"""Tests for ``src.evolution.crossover.torch_simplex_crossover``.

Simplex crossover blends the trainable weights of several parent
encoders/decoders into a child using

    child = primary + r * (mean(others) - primary)

applied element-wise to every parameter tensor. These tests pin two things
that a previous no-op bug got wrong:

* the child's parameters are actually *updated* to the blended values (the
  bug rebound a local ``state_dict`` dict entry without writing back into the
  module, so the child silently kept the primary's weights); and
* every parameter row is blended -- including a trailing "value" output row
  on a multi-output decoder, which is exactly what the RL trainers rely on.

Parents must be left untouched, since the child is meant to be an
independent new module.
"""

from __future__ import annotations

import math

import torch

import pytest

from src.circuits.circuit import CircuitGenome
from src.circuits.decoder import ClippedDecoder, initialize_decoder
from src.circuits.encoder import IdentityEncoder, initialize_encoder
from src.circuits.gate import Gate
from src.circuits.gate_specifications import GateSpecifications
from src.circuits.pennylane_gate_specifications import pennylane_gate_specifications
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.circuits.registers import expand_registers
from src.evolution.crossover import (
    binary_crossover,
    crossover_encoder_decoder,
    exponential_crossover,
    n_ary_crossover,
    torch_simplex_crossover,
)


def _snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Returns a detached, cloned copy of a module's ``state_dict``.

    Args:
        module: The module whose parameters should be snapshotted.

    Returns:
        A mapping from parameter name to a detached clone of its tensor.
    """

    return {
        name: tensor.detach().clone() for name, tensor in module.state_dict().items()
    }


def _expected_simplex(
    snapshots: list[dict[str, torch.Tensor]], r: float
) -> dict[str, torch.Tensor]:
    """Computes the expected simplex-crossover result from parent snapshots.

    This mirrors the documented formula independently of the implementation
    under test, so a bug in the implementation cannot be masked by reusing it.

    Args:
        snapshots: Per-parent snapshots (``snapshots[0]`` is the primary).
        r: The line-search blend factor.

    Returns:
        A mapping from parameter name to the expected child tensor.
    """

    primary = snapshots[0]
    others = snapshots[1:]

    expected: dict[str, torch.Tensor] = {}
    for name, primary_tensor in primary.items():
        mean_others = torch.stack([snap[name] for snap in others]).mean(dim=0)
        expected[name] = primary_tensor + r * (mean_others - primary_tensor)
    return expected


def _linear_module(kind: str, n_inputs: int, n_outputs: int) -> torch.nn.Module:
    """Builds a trainable linear encoder or decoder.

    Args:
        kind: Either ``"encoder"`` or ``"decoder"``.
        n_inputs: Input feature dimension.
        n_outputs: Output feature dimension.

    Returns:
        A ``LinearEncoder`` or ``LinearDecoder`` with random initial weights.
    """

    if kind == "encoder":
        return initialize_encoder(
            target="pennylane",
            encoding_str="linear",
            n_inputs=n_inputs,
            n_outputs=n_outputs,
        )
    return initialize_decoder(
        target="pennylane",
        decoding_str="linear",
        n_inputs=n_inputs,
        n_outputs=n_outputs,
    )


@pytest.mark.parametrize("r", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("n_parents", [2, 3])
@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_simplex_crossover_matches_formula(kind: str, n_parents: int, r: float) -> None:
    """The child equals ``primary + r * (mean(others) - primary)`` element-wise.

    Args:
        kind: Whether to cross encoders or decoders.
        n_parents: Number of parents (primary plus one or more others).
        r: The blend factor.
    """

    torch.manual_seed(0)
    modules = [_linear_module(kind, n_inputs=4, n_outputs=3) for _ in range(n_parents)]
    snapshots = [_snapshot(module) for module in modules]

    child = torch_simplex_crossover(modules, r)

    expected = _expected_simplex(snapshots, r)
    child_state = child.state_dict()
    assert set(child_state.keys()) == set(expected.keys())
    for name, expected_tensor in expected.items():
        assert torch.allclose(child_state[name], expected_tensor, atol=1e-6), name


def test_simplex_crossover_r_zero_returns_primary_weights() -> None:
    """With ``r = 0`` the child weights equal the primary's (no blending)."""

    torch.manual_seed(1)
    modules = [_linear_module("decoder", n_inputs=4, n_outputs=3) for _ in range(3)]
    primary_snapshot = _snapshot(modules[0])

    child = torch_simplex_crossover(modules, r=0.0)

    child_state = child.state_dict()
    for name, primary_tensor in primary_snapshot.items():
        assert torch.allclose(child_state[name], primary_tensor, atol=1e-6), name


def test_simplex_crossover_updates_all_rows_including_value_output() -> None:
    """Every output row is blended -- the regression guard for the no-op bug.

    A three-output decoder is used to mimic the RL "policy + value" decoder,
    where the last row is the state-value output. With the primary filled with
    zeros, the others with a constant, and ``r = 1.0``, a correctly-updated
    child must equal that constant on *every* row, including the value row.
    The pre-fix implementation left the child equal to the primary (all
    zeros), so this fails loudly if the write-back regresses.
    """

    decoders = [
        initialize_decoder(
            target="pennylane", decoding_str="linear", n_inputs=4, n_outputs=3
        )
        for _ in range(3)
    ]
    with torch.no_grad():
        decoders[0].layer.weight.fill_(0.0)
        decoders[0].layer.bias.fill_(0.0)
        decoders[1].layer.weight.fill_(2.0)
        decoders[1].layer.bias.fill_(2.0)
        decoders[2].layer.weight.fill_(2.0)
        decoders[2].layer.bias.fill_(2.0)

    child = torch_simplex_crossover(decoders, r=1.0)

    weight = child.layer.weight
    bias = child.layer.bias

    # not left at the primary's zeros anywhere...
    assert not torch.allclose(weight, torch.zeros_like(weight))
    # ...and specifically the trailing value row (index 2) is blended
    assert torch.allclose(weight[2], torch.full_like(weight[2], 2.0))
    assert torch.allclose(bias, torch.full_like(bias, 2.0))
    # the full tensor is the constant, i.e. all rows updated
    assert torch.allclose(weight, torch.full_like(weight, 2.0))


@pytest.mark.parametrize("r", [0.3, 0.5, 1.0])
def test_simplex_crossover_leaves_parents_unmodified(r: float) -> None:
    """Crossover must not mutate any parent module in place.

    Args:
        r: The blend factor.
    """

    torch.manual_seed(2)
    modules = [_linear_module("decoder", n_inputs=4, n_outputs=3) for _ in range(3)]
    snapshots = [_snapshot(module) for module in modules]

    torch_simplex_crossover(modules, r)

    for module, snapshot in zip(modules, snapshots):
        current = module.state_dict()
        for name, original in snapshot.items():
            assert torch.allclose(current[name], original, atol=1e-8), name


def test_simplex_crossover_child_is_independent_of_primary() -> None:
    """The child is a distinct module whose later edits don't touch the primary."""

    torch.manual_seed(3)
    modules = [_linear_module("encoder", n_inputs=4, n_outputs=3) for _ in range(2)]
    primary_snapshot = _snapshot(modules[0])

    child = torch_simplex_crossover(modules, r=0.5)
    assert child is not modules[0]

    with torch.no_grad():
        child.layer.weight.add_(1.0)

    # mutating the child must leave the primary untouched
    current_primary = modules[0].state_dict()
    for name, original in primary_snapshot.items():
        assert torch.allclose(current_primary[name], original, atol=1e-8), name


def _genome_with_coders(genome_number: int, encoder, decoder) -> CircuitGenome:
    """Builds a minimal genome carrying the given encoder and decoder.

    Args:
        genome_number: Unique genome identifier.
        encoder: The encoder to attach.
        decoder: The decoder to attach.

    Returns:
        A :class:`CircuitGenome` with ``encoder``/``decoder`` set.
    """

    genome = CircuitGenome(
        genome_number=genome_number,
        target="pennylane",
        input_qubits=expand_registers({"q": 2}),
    )
    genome.encoder = encoder
    genome.decoder = decoder
    return genome


def test_crossover_encoder_decoder_blends_trainable_modules() -> None:
    """``crossover_encoder_decoder`` runs simplex crossover on trainable coders."""

    torch.manual_seed(4)
    encoders = [_linear_module("encoder", n_inputs=4, n_outputs=3) for _ in range(3)]
    decoders = [_linear_module("decoder", n_inputs=4, n_outputs=3) for _ in range(3)]

    encoder_snapshots = [_snapshot(e) for e in encoders]
    decoder_snapshots = [_snapshot(d) for d in decoders]

    parents = [_genome_with_coders(i, encoders[i], decoders[i]) for i in range(3)]

    r = 0.5
    child_encoder, child_decoder = crossover_encoder_decoder(parents, r)

    expected_encoder = _expected_simplex(encoder_snapshots, r)
    for name, expected_tensor in expected_encoder.items():
        assert torch.allclose(
            child_encoder.state_dict()[name], expected_tensor, atol=1e-6
        ), name

    expected_decoder = _expected_simplex(decoder_snapshots, r)
    for name, expected_tensor in expected_decoder.items():
        assert torch.allclose(
            child_decoder.state_dict()[name], expected_tensor, atol=1e-6
        ), name


def test_crossover_encoder_decoder_copies_non_trainable_coders() -> None:
    """Non-trainable coders are copied from the primary rather than blended."""

    identity_encoders = [IdentityEncoder(n_inputs=4, n_outputs=4) for _ in range(3)]
    clipped_decoders = [ClippedDecoder(n_inputs=4, n_outputs=2) for _ in range(3)]
    parents = [
        _genome_with_coders(i, identity_encoders[i], clipped_decoders[i])
        for i in range(3)
    ]

    child_encoder, child_decoder = crossover_encoder_decoder(parents, r=0.5)

    # IdentityEncoder.copy()/ClippedDecoder.copy() return themselves (stateless),
    # so the child coders come from the primary parent, not the others.
    assert child_encoder is parents[0].encoder
    assert child_decoder is parents[0].decoder


def test_exponential_crossover_copies_parent_gates() -> None:
    """Exponential children hold distinct gate objects from both parents."""

    def _parent(
        genome_number: int, depth: float, innovation_number: int
    ) -> CircuitGenome:
        """Builds a one-gate genome for exponential crossover.

        Args:
            genome_number: Identity stamped on the parent.
            depth: Gate depth in ``(0, 1)``.
            innovation_number: Historical marking.

        Returns:
            A pennylane genome with one ``ry`` gate.
        """

        genome = CircuitGenome(
            genome_number=genome_number,
            input_qubits=expand_registers({"i": 2}),
            output_qubits=expand_registers({"o": 2}),
            target="pennylane",
        )
        genome.hyperparameters = {}
        genome.add_existing_gate(
            Gate(
                depth=depth,
                method_name="ry",
                qubits=[("i", 0)],
                parameters={"phi": 0.1 * genome_number},
                innovation_number=innovation_number,
                target="pennylane",
                enabled=True,
            )
        )
        genome.encoder = None
        genome.decoder = None
        return genome

    parent1 = _parent(1, 0.2, 1)
    parent2 = _parent(2, 0.8, 2)
    child = CircuitGenome(
        genome_number=3,
        input_qubits=expand_registers({"i": 2}),
        output_qubits=expand_registers({"o": 2}),
        target="pennylane",
        metadata={},
    )
    child.encoder = None
    child.decoder = None
    exponential_crossover(child, parent1, parent2)
    assert child.gates
    parent_ids = {id(gate) for gate in parent1.gates + parent2.gates}
    assert {id(gate) for gate in child.gates}.isdisjoint(parent_ids)
    child.gates[0].enabled = False
    assert parent1.gates[0].enabled
    assert parent2.gates[0].enabled


def _registry(target: str) -> GateSpecifications:
    """Returns the gate registry for ``target``.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.

    Returns:
        That backend's specifications.
    """

    if target == "qiskit":
        return qiskit_gate_specifications
    return pennylane_gate_specifications


def _bare(target: str, number: int) -> CircuitGenome:
    """Returns an empty genome with no classical stages.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
        number: Genome number.

    Returns:
        A genome whose encoder and decoder are ``None``.
    """

    genome = CircuitGenome(
        genome_number=number,
        target=target,
        input_qubits=expand_registers({"q": 2}),
        metadata={},
    )
    genome.encoder = None
    genome.decoder = None
    return genome


def _share(
    target: str, method_name: str, value_rows: list[list[float]]
) -> list[CircuitGenome]:
    """Returns parents that share one gate and differ only in its angles.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
        method_name: Gate method name.
        value_rows: One angle list per parent, in specification order.

    Returns:
        One genome per row. Every copy keeps the first gate's innovation number.
    """

    specification = _registry(target)[method_name]
    qubits = [("q", index) for index in range(specification.n_qubits)]
    parents: list[CircuitGenome] = []
    for number, values in enumerate(value_rows):
        parent = _bare(target, number)
        parameters = {
            name: value for name, value in zip(specification.parameters, values)
        }
        if not parents:
            parent.add_gate(
                depth=0.5,
                method_name=method_name,
                qubits=qubits,
                parameters=parameters,
            )
        else:
            copied = parents[0].gates[0].copy()
            copied.parameters = parameters
            parent.add_existing_gate(copied)
        parents.append(parent)
    return parents


def _child_angle(child: CircuitGenome, name: str) -> float:
    """Returns one parameter of the child's only gate.

    Args:
        child: A genome produced by crossover.
        name: Parameter name.

    Returns:
        That parameter's value.
    """

    return float(child.gates[0].parameters[name])


def test_binary_crossover_uses_the_short_arc() -> None:
    """Parents near opposite sides of ``±π`` step across ``π``, not through ``0``.

    ``c1=c2`` fixes the line-search coefficient without patching
    ``random.uniform``, which this function also uses for keep rates. A
    quarter step along the ``0.2`` short arc lands at ``π - 0.05``, clear of
    the ``±π`` wrap point, so float rounding cannot flip its sign. The long
    arc would land near ``π/2``. Shifting a parent by ``2π`` does not change
    the child.
    """

    origin = math.pi - 0.1
    other = -math.pi + 0.1
    parents = _share("qiskit", "rx", [[origin], [other]])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.25, c2=0.25)
    assert _child_angle(child, "theta") == pytest.approx(math.pi - 0.05)

    shifted = _share("qiskit", "rx", [[origin], [other + 2.0 * math.pi]])
    shifted_child = _bare("qiskit", 11)
    binary_crossover(shifted_child, shifted[0], shifted[1], c1=0.25, c2=0.25)
    assert _child_angle(shifted_child, "theta") == pytest.approx(
        _child_angle(child, "theta"), abs=1e-8
    )
    assert parents[0].gates[0].parameters["theta"] == pytest.approx(origin)


def test_binary_crossover_on_pennylane_uses_the_short_arc() -> None:
    """PennyLane ``RX`` stores its angle as ``phi`` and uses the same short arc."""

    parents = _share("pennylane", "rx", [[math.pi - 0.1], [-math.pi + 0.1]])
    child = _bare("pennylane", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.25, c2=0.25)
    assert _child_angle(child, "phi") == pytest.approx(math.pi - 0.05)


def test_zero_line_search_wraps_the_primary_angle() -> None:
    """``r=0`` stores the wrapped primary angle, not the raw float."""

    parents = _share("qiskit", "rx", [[math.pi + 0.5], [0.2]])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.0, c2=0.0)
    assert _child_angle(child, "theta") == pytest.approx(-math.pi + 0.5)


def test_antipodal_binary_crossover_is_deterministic() -> None:
    """A step of exactly half a period takes the negative direction, ``-π/2``."""

    def child_angle() -> float:
        parents = _share("qiskit", "rx", [[0.0], [math.pi]])
        child = _bare("qiskit", 10)
        binary_crossover(child, parents[0], parents[1], c1=0.5, c2=0.5)
        return _child_angle(child, "theta")

    assert child_angle() == pytest.approx(-math.pi / 2.0)
    assert child_angle() == pytest.approx(child_angle())


def test_n_ary_matched_crossover_is_invariant_to_full_periods() -> None:
    """A full-period shift of a secondary parent does not change the child.

    The quarter step lands at ``π - 0.05``, clear of the ``±π`` wrap point.
    """

    origin = math.pi - 0.1
    other = -math.pi + 0.1
    parents = _share("qiskit", "rx", [[origin], [other]])
    child = _bare("qiskit", 10)
    n_ary_crossover(child, parents, c1=0.25, c2=0.25)
    assert _child_angle(child, "theta") == pytest.approx(math.pi - 0.05)

    shifted = _share("qiskit", "rx", [[origin], [other + 4.0 * math.pi]])
    shifted_child = _bare("qiskit", 11)
    n_ary_crossover(shifted_child, shifted, c1=0.25, c2=0.25)
    assert _child_angle(shifted_child, "theta") == pytest.approx(
        math.pi - 0.05, abs=1e-8
    )

    crx = _share("qiskit", "crx", [[0.5], [0.5 + 4.0 * math.pi]])
    crx_child = _bare("qiskit", 12)
    n_ary_crossover(crx_child, crx, c1=0.5, c2=0.5)
    assert _child_angle(crx_child, "theta") == pytest.approx(0.5)

    crx_shifted = _share("qiskit", "crx", [[0.5], [0.5 + 8.0 * math.pi]])
    crx_shifted_child = _bare("qiskit", 13)
    n_ary_crossover(crx_shifted_child, crx_shifted, c1=0.5, c2=0.5)
    assert _child_angle(crx_shifted_child, "theta") == pytest.approx(0.5, abs=1e-8)


def test_n_ary_secondary_only_crossover_is_invariant_to_full_periods() -> None:
    """Gates absent from the primary parent still recombine on the short arc.

    ``other_keep_rate`` is above 1 so the keep-rate draw cannot drop the gate.
    The reference angle is the first secondary parent. The secondaries are
    ``0.4`` apart across ``±π``, so their mean is ``π + 0.1``, stored as
    ``-π + 0.1``: clear of the wrap point. A plain average would give ``0.1``.
    """

    origin = math.pi - 0.1
    other = -math.pi + 0.3
    secondaries = _share("qiskit", "rx", [[origin], [other]])
    primary = _bare("qiskit", 20)
    child = _bare("qiskit", 21)
    n_ary_crossover(child, [primary, *secondaries], other_keep_rate=2.0, c1=0.5, c2=0.5)
    assert _child_angle(child, "theta") == pytest.approx(-math.pi + 0.1)

    shifted = _share("qiskit", "rx", [[origin + 2.0 * math.pi], [other]])
    shifted_child = _bare("qiskit", 22)
    n_ary_crossover(
        shifted_child,
        [_bare("qiskit", 23), *shifted],
        other_keep_rate=2.0,
        c1=0.5,
        c2=0.5,
    )
    assert _child_angle(shifted_child, "theta") == pytest.approx(
        -math.pi + 0.1, abs=1e-8
    )

    crx = _share("qiskit", "crx", [[0.5], [1.5]])
    crx_child = _bare("qiskit", 24)
    n_ary_crossover(
        crx_child, [_bare("qiskit", 25), *crx], other_keep_rate=2.0, c1=1.0, c2=1.0
    )
    shifted_crx = _share("qiskit", "crx", [[0.5 + 4.0 * math.pi], [1.5]])
    shifted_crx_child = _bare("qiskit", 26)
    n_ary_crossover(
        shifted_crx_child,
        [_bare("qiskit", 27), *shifted_crx],
        other_keep_rate=2.0,
        c1=1.0,
        c2=1.0,
    )
    assert _child_angle(shifted_crx_child, "theta") == pytest.approx(
        _child_angle(crx_child, "theta"), abs=1e-8
    )


def test_n_ary_controlled_u_uses_each_parameter_period() -> None:
    """The same ``2.5π`` gap is a different short step on ``theta`` and ``phi``.

    ``theta`` has period ``4π``, so its short step is ``-1.5π`` and a half step
    moves it to ``0.3 - 0.75π``. ``phi`` has period ``2π``, so its short step
    is ``+0.5π`` and it moves to ``0.4 + 0.25π``. Neither lands on a
    half-period tie, so the result does not depend on float rounding.
    """

    gap = 2.5 * math.pi
    parents = _share(
        "qiskit",
        "cu",
        [[0.3, 0.4, 0.0, 0.0], [0.3 + gap, 0.4 + gap, 0.0, 0.0]],
    )
    child = _bare("qiskit", 10)
    n_ary_crossover(child, parents, c1=0.5, c2=0.5)
    assert _child_angle(child, "theta") == pytest.approx(0.3 - 0.75 * math.pi)
    assert _child_angle(child, "phi") == pytest.approx(0.4 + 0.25 * math.pi)


def test_exponential_crossover_copies_angles_unchanged() -> None:
    """Exponential crossover copies the stored float, including one past ``π``."""

    outside = 10.0
    first = _share("qiskit", "rx", [[outside]])
    first[0].gates[0].depth = 0.2
    second = _share("qiskit", "rx", [[outside]])
    second[0].gates[0].depth = 0.8
    child = _bare("qiskit", 10)
    exponential_crossover(child, first[0], second[0])
    assert child.gates
    for gate in child.gates:
        assert gate.parameters["theta"] == pytest.approx(outside)


def test_binary_crossover_rejects_a_non_angle_before_inserting_the_gate() -> None:
    """A rotation vector raises, and the child does not receive that gate."""

    parents = _share("qiskit", "rv", [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    child = _bare("qiskit", 10)
    with pytest.raises(ValueError, match="no angular period"):
        binary_crossover(child, parents[0], parents[1], c1=0.5, c2=0.5)
    assert child.gates == []


def _same_angle(
    target: str, method_name: str, name: str, left: float, right: float
) -> None:
    """Asserts two stored angles are the same point on the parameter's period.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
        method_name: Gate method name.
        name: Parameter name.
        left: First stored angle.
        right: Second stored angle.
    """

    displacement = _registry(target)[method_name].parameter_displacement(
        name, left, right
    )
    assert displacement == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    ("method_name", "origin", "other", "coefficient", "expected"),
    [
        ("rx", math.pi - 0.1, -math.pi + 0.1, -1.0, math.pi - 0.3),
        ("rx", math.pi - 0.1, -math.pi + 0.1, -2.0, math.pi - 0.5),
        ("crx", 2.0 * math.pi - 0.1, -2.0 * math.pi + 0.1, -1.0, 2.0 * math.pi - 0.3),
        ("crx", 2.0 * math.pi - 0.1, -2.0 * math.pi + 0.1, -2.0, 2.0 * math.pi - 0.5),
    ],
)
def test_negative_line_search_extrapolates_along_the_short_arc(
    method_name: str, origin: float, other: float, coefficient: float, expected: float
) -> None:
    """A negative coefficient steps away from the second parent along the short arc.

    The default draw of the coefficient is uniform on ``[-2, 0.5]``, so
    extrapolation is the common case.

    Args:
        method_name: ``"rx"`` or ``"crx"``.
        origin: Primary angle.
        other: Secondary angle.
        coefficient: Fixed line-search coefficient.
        expected: Wrapped child angle.
    """

    parents = _share("qiskit", method_name, [[origin], [other]])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=coefficient, c2=coefficient)
    assert _child_angle(child, "theta") == pytest.approx(expected)


def test_binary_controlled_rotation_crosses_the_four_pi_boundary() -> None:
    """``CRX`` parents on opposite sides of ``±2π`` step across ``2π``, not through ``0``.

    A quarter step lands at ``2π - 0.05``, clear of the ``±2π`` wrap point.
    The long arc would land near ``π``.
    """

    parents = _share("qiskit", "crx", [[2.0 * math.pi - 0.1], [-2.0 * math.pi + 0.1]])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.25, c2=0.25)
    assert _child_angle(child, "theta") == pytest.approx(2.0 * math.pi - 0.05)


# Parent angles ``1.5π`` apart: on a ``4π`` period the short step is ``+1.5π``,
# while a ``2π`` wrap would take ``-0.5π``. Unlike shifts by whole multiples of
# ``2π``, this separates the two periods, so a controlled rotation recombined on
# the wrong period gives a different child.
_CRX_ANGLE = {"qiskit": "theta", "pennylane": "phi"}


@pytest.mark.parametrize("target", ["qiskit", "pennylane"])
def test_binary_controlled_rotation_steps_on_the_four_pi_period(target: str) -> None:
    """A ``1.5π`` gap is a forward step on ``4π``; a ``2π`` wrap would go backward.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    parents = _share(target, "crx", [[0.1], [0.1 + 1.5 * math.pi]])
    child = _bare(target, 10)
    binary_crossover(child, parents[0], parents[1], c1=0.5, c2=0.5)
    assert _child_angle(child, _CRX_ANGLE[target]) == pytest.approx(
        0.1 + 0.75 * math.pi
    )


@pytest.mark.parametrize("target", ["qiskit", "pennylane"])
def test_n_ary_controlled_rotation_steps_on_the_four_pi_period(target: str) -> None:
    """The mean of the shortest ``4π`` steps is ``+1.5π``, not the ``2π`` ``-0.5π``.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    parents = _share(target, "crx", [[0.0], [1.4 * math.pi], [1.6 * math.pi]])
    child = _bare(target, 10)
    n_ary_crossover(child, parents, c1=0.5, c2=0.5)
    assert _child_angle(child, _CRX_ANGLE[target]) == pytest.approx(0.75 * math.pi)


@pytest.mark.parametrize("target", ["qiskit", "pennylane"])
def test_n_ary_secondary_only_controlled_rotation_averages_on_four_pi(
    target: str,
) -> None:
    """A gate only in secondary parents averages ``0`` and ``1.5π`` to ``0.75π``.

    A ``2π`` wrap would average the steps ``0`` and ``-0.5π`` to ``-0.25π``.
    ``other_keep_rate`` is above 1 so the gate is always kept.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    secondaries = _share(target, "crx", [[0.0], [1.5 * math.pi]])
    child = _bare(target, 10)
    n_ary_crossover(
        child,
        [_bare(target, 11), *secondaries],
        other_keep_rate=2.0,
        c1=0.5,
        c2=0.5,
    )
    assert _child_angle(child, _CRX_ANGLE[target]) == pytest.approx(0.75 * math.pi)


def test_n_ary_crossover_averages_several_secondary_parents() -> None:
    """Three parents do not reduce to recombination with only the first secondary."""

    parents = _share("qiskit", "rx", [[0.0], [0.4], [-0.2]])
    child = _bare("qiskit", 10)
    n_ary_crossover(child, parents, c1=0.5, c2=0.5)
    assert _child_angle(child, "theta") == pytest.approx(0.05)


def test_n_ary_crossover_on_pennylane_uses_several_parents() -> None:
    """PennyLane n-ary crossover uses ``phi`` and the same anchored average."""

    parents = _share(
        "pennylane", "rx", [[math.pi - 0.1], [-math.pi + 0.1], [math.pi - 0.1]]
    )
    child = _bare("pennylane", 10)
    n_ary_crossover(child, parents, c1=0.5, c2=0.5)
    assert _child_angle(child, "phi") == pytest.approx(math.pi - 0.05)


def test_shifting_the_primary_parent_by_a_full_period_is_the_same_child() -> None:
    """A full-period change of the reference angle does not change the child."""

    origin = math.pi - 0.1
    other = -math.pi + 0.1
    parents = _share("qiskit", "rx", [[origin], [other]])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.5, c2=0.5)

    shifted = _share("qiskit", "rx", [[origin + 2.0 * math.pi], [other]])
    shifted_child = _bare("qiskit", 11)
    binary_crossover(shifted_child, shifted[0], shifted[1], c1=0.5, c2=0.5)
    _same_angle(
        "qiskit",
        "rx",
        "theta",
        _child_angle(child, "theta"),
        _child_angle(shifted_child, "theta"),
    )


def test_parameterless_gates_are_copied_without_recombination() -> None:
    """A shared ``cx`` is inherited as structure, with no angle to wrap."""

    parents = _share("qiskit", "cx", [[], []])
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], parents[1], c1=0.5, c2=0.5)
    assert len(child.gates) == 1
    assert child.gates[0].method_name == "cx"
    assert child.gates[0].parameters == {}
    assert child.gates[0].innovation_number == parents[0].gates[0].innovation_number


def test_an_unmatched_gate_keeps_its_stored_angle() -> None:
    """A gate present in only one parent is copied, including an angle past ``π``."""

    parents = _share("qiskit", "rx", [[10.0]])
    other = _bare("qiskit", 2)
    child = _bare("qiskit", 10)
    binary_crossover(child, parents[0], other, best_keep_rate=2.0, c1=0.0, c2=0.0)
    assert len(child.gates) == 1
    assert _child_angle(child, "theta") == pytest.approx(10.0)
