"""Tests for device-card noise (Dr. Vogt's optimal-control gate channels).

A small hand-written card stands in for the real ones in
``device_cards/``, so the numbers below are easy to check by hand and
the tests do not depend on which cards are checked in.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.noise import PennyLaneNoiseModel
from src.noise.compiled_schedule import ChipGate, CompiledSchedule
from src.noise.device_card import (
    card_timeline,
    hardware_metrics,
    idle_error_probability,
    idle_ptm_diagonal,
    kraus_from_pauli_probabilities,
    load_device_card,
    resolve_device_card,
    wired_slot_pairs,
)
from tests.test_noise_targets import _build_genome, _quantum_probs


def _two_qubit_paulis(p_error: float) -> dict[str, float]:
    """A two-qubit Pauli channel with ``p_error`` spread over the 15 errors.

    Args:
        p_error: The total error probability.

    Returns:
        Pauli pair -> probability.
    """

    labels = [a + b for a in "IXYZ" for b in "IXYZ"]
    return {
        label: (1.0 - p_error if label == "II" else p_error / 15.0) for label in labels
    }


def _write_card(directory: Path, idle: bool = True) -> Path:
    """Writes a small device card.

    ``h`` and ``x`` take 50 ns and err with probability 0.01 (an X error), and
    ``cx`` takes 200 ns and errs with probability 0.03. The idle channel's
    transfer diagonal is 0.99 (X, Y) and 0.98 (Z) at 50 ns and the squares at
    100 ns.

    Args:
        directory: Where to write it.
        idle: Whether to include idle data.

    Returns:
        The card file's path.
    """

    one_qubit = {"I": 0.99, "X": 0.01, "Y": 0.0, "Z": 0.0}
    card = {
        "architecture": "test",
        "model": "unit",
        "gates": {
            "h": {"T_ns": 50.0, "wires": 1, "pauli_error": one_qubit},
            "x": {"T_ns": 50.0, "wires": 1, "pauli_error": one_qubit},
            "cx": {"T_ns": 200.0, "wires": 2, "pauli_error": _two_qubit_paulis(0.03)},
        },
        "idle": (
            {
                "50": {"ptm_error_diag": {"I": 1.0, "X": 0.99, "Y": 0.99, "Z": 0.98}},
                "100": {
                    "ptm_error_diag": {
                        "I": 1.0,
                        "X": 0.99**2,
                        "Y": 0.99**2,
                        "Z": 0.98**2,
                    }
                },
            }
            if idle
            else {}
        ),
    }
    path = directory / "device_card_unit.json"
    path.write_text(json.dumps(card))
    return path


def _parse(flags: list[str]) -> argparse.Namespace:
    """Parses noise flags.

    Args:
        flags: The command-line flags.

    Returns:
        The parsed namespace.
    """

    parser = argparse.ArgumentParser()
    PennyLaneNoiseModel.initialize_parser(parser)
    return parser.parse_args(flags)


def test_load_device_card_keeps_what_the_noise_needs(tmp_path: Path) -> None:
    """The compact card keeps durations, channels and idle data, by name.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    card = load_device_card(str(_write_card(tmp_path)))

    assert card["name"] == "unit"
    assert card["gates"]["cx"]["T_ns"] == 200.0
    assert card["gates"]["h"]["pauli_error"]["X"] == 0.01
    assert set(card["idle"]) == {"50.0", "100.0"}
    assert card["wired_pairs"] is None
    json.dumps(card)  # it travels in genome hyperparameters


def test_missing_cards_and_gates_are_reported(tmp_path: Path) -> None:
    """An unknown card lists what exists; a card without cx is refused.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    with pytest.raises(ValueError, match="no device card"):
        resolve_device_card("no_such_card")

    path = _write_card(tmp_path)
    raw = json.loads(path.read_text())
    del raw["gates"]["cx"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="cx"):
        load_device_card(str(path))


def test_kraus_operators_are_trace_preserving() -> None:
    """Negative twirl entries are clipped and the rest renormalized."""

    kraus = kraus_from_pauli_probabilities(
        {"I": 0.98, "X": 0.015, "Y": -0.001, "Z": 0.004}
    )
    total = sum(k.conj().T @ k for k in kraus)

    assert len(kraus) == 3
    assert np.allclose(total, np.eye(2))


def test_idle_channel_interpolates_and_extrapolates(tmp_path: Path) -> None:
    """Grid points are exact, between them log-linear, beyond them a power.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    card = load_device_card(str(_write_card(tmp_path)))

    assert idle_ptm_diagonal(card, 50.0)["Z"] == pytest.approx(0.98)
    assert idle_ptm_diagonal(card, 75.0)["Z"] == pytest.approx(0.98**1.5)
    assert idle_ptm_diagonal(card, 200.0)["Z"] == pytest.approx(0.98**4)
    assert idle_ptm_diagonal(card, 0.0) is None
    # p_I = (1 + 0.99 + 0.99 + 0.98) / 4 at 50 ns
    assert idle_error_probability(card, 50.0) == pytest.approx(1 - 3.96 / 4)

    no_idle = load_device_card(str(_write_card(tmp_path, idle=False)))
    assert idle_error_probability(no_idle, 500.0) == 0.0


def test_timeline_and_hardware_metrics(tmp_path: Path) -> None:
    """Waits, makespan and p_fail for a hand-built translation.

    Wire 0 runs ``h`` (0-50 ns) and wire 1 ``x`` (0-50 ns); a ``cx`` on wires
    0 and 1 follows (50-250 ns). Wire 2 is free from the start, so its ``h``
    runs at 0-50 ns and it then idles 200 ns until the end.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    card = load_device_card(str(_write_card(tmp_path)))
    first, second, third = object(), object(), object()
    schedule = CompiledSchedule(
        per_gate={
            id(first): [ChipGate("h", [0], [0]), ChipGate("rz", [0], [0])],
            id(second): [ChipGate("x", [1], [1]), ChipGate("cx", [0, 1], [0, 1])],
            id(third): [ChipGate("h", [2], [2])],
        },
        final_slot=[0, 1, 2],
    )

    timeline = card_timeline(schedule, card, n_wires=3)

    assert timeline.makespan_ns == 250.0
    assert timeline.idle_before[id(second)] == {}  # both wires free at 50 ns
    assert timeline.idle_at_end == [0.0, 0.0, 200.0]

    metrics = hardware_metrics(timeline, card)
    success = 0.99**3 * 0.97 * (1 - idle_error_probability(card, 200.0))
    assert metrics["p_fail"] == pytest.approx(1 - success)
    assert metrics["total_time_ns"] == 250.0
    assert metrics["n_entanglers"] == 1.0


def test_flags_build_device_card_noise(tmp_path: Path) -> None:
    """--noise_device_card selects the type, and the settings round-trip.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    card = str(_write_card(tmp_path))
    model = PennyLaneNoiseModel.from_args(_parse(["--noise_device_card", card]))

    assert model.noise_type == "device_card"
    assert model.device_name() == "default.mixed"
    assert model.apply_idle
    again = PennyLaneNoiseModel.from_hyperparameters(model.to_hyperparameters())
    assert again.device_card == model.device_card

    off = PennyLaneNoiseModel.from_args(
        _parse(["--noise_device_card", card, "--no-noise_idle"])
    )
    assert not off.apply_idle

    with pytest.raises(ValueError, match="needs --noise_device_card"):
        PennyLaneNoiseModel.from_args(_parse(["--noise_type", "device_card"]))
    with pytest.raises(ValueError, match="only works with --noise_type device_card"):
        PennyLaneNoiseModel.from_args(
            _parse(["--noise_device_card", card, "--noise_type", "depolarizing"])
        )


def test_chip_wiring_comes_from_the_coupling_map() -> None:
    """Only the chosen qubits' couplings become wired wire pairs."""

    raw = {
        "backend": {
            "name": "fake",
            "n_qubits": 5,
            "coupling_map": [[0, 1], [1, 0], [1, 2], [2, 3], [3, 4], [4, 0]],
        }
    }

    assert wired_slot_pairs(raw, [2, 1, 0]) == [[0, 1], [1, 2]]
    assert wired_slot_pairs(raw, [0, 4, 3]) == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="not on fake"):
        wired_slot_pairs(raw, [7])


def test_calibration_supplies_only_the_wiring(tmp_path: Path) -> None:
    """With a calibration file, the card keeps its rates and takes the chip's wiring.

    Uses the calibration packaged with Qiskit's offline ``FakeTorino``, saved
    as a stored calibration file. Torino qubits 0-1-2 are a line, so wires 0
    and 2 are not wired, and a gate between them needs routing moves.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from src.noise.calibration.backends import (
        fetch_raw_calibration,
        save_raw_calibration,
    )

    raw = fetch_raw_calibration(fake_provider.FakeTorino())
    calibration = save_raw_calibration(raw, tmp_path / "calibration")
    card = str(_write_card(tmp_path))

    model = PennyLaneNoiseModel.from_args(
        _parse(
            [
                "--noise_device_card",
                card,
                "--noise_calibration",
                str(calibration),
                "--noise_qubits",
                "0,1,2",
            ]
        )
    )

    assert model.noise_type == "device_card"
    assert model.per_qubit is None  # no chip rates
    assert model.device_card["wired_pairs"] == [[0, 1], [1, 2]]
    assert model.device_card["wiring"]["qubits"] == [0, 1, 2]
    assert model.device_card["gates"]["cx"]["T_ns"] == 200.0

    with pytest.raises(ValueError, match="go together"):
        PennyLaneNoiseModel.from_args(
            _parse(
                ["--noise_device_card", card, "--noise_calibration", str(calibration)]
            )
        )


def test_card_from_chip_matches_the_chip_numbers() -> None:
    """A calibration card's channels reproduce IBM's errors and durations."""

    from src.noise.calibration_card import card_from_chip
    from src.noise.device_card import gate_error_probability

    per_qubit = {
        "qubits": [3, 4],
        "t1": [100e-6, 300e-6],
        "t2": [80e-6, 120e-6],
        "gate_error_1q": [2e-4, 4e-4],
        "gate_time_1q": [30e-9, 40e-9],
        "pairs": {"3-4": {"gate_error_2q": 5e-3, "gate_time_2q": 70e-9}},
    }

    card = card_from_chip(per_qubit, "ibm_test", "2026-11-06T12:00:00Z")

    assert card["name"] == "calibration_ibm_test_2026-11-06"
    assert card["gates"]["h"]["T_ns"] == pytest.approx(35.0)  # median time
    assert card["gates"]["cx"]["T_ns"] == pytest.approx(70.0 + 2 * 35.0)
    # average gate error 3e-4 (the median) is process error 3e-4 * 3 / 2
    assert gate_error_probability(card, "h") == pytest.approx(4.5e-4)
    error_cx = 1 - (1 - 5e-3) * (1 - 3e-4) ** 2
    assert gate_error_probability(card, "cx") == pytest.approx(error_cx * 5 / 4)
    for gate in ("h", "x", "cx"):
        assert sum(card["gates"][gate]["pauli_error"].values()) == pytest.approx(1.0)
    # idle: X/Y decay with T2 (median 100 us), Z with T1 (median 200 us)
    assert card["idle"]["100.0"]["X"] == pytest.approx(math.exp(-100e-9 / 100e-6))
    assert card["idle"]["100.0"]["Z"] == pytest.approx(math.exp(-100e-9 / 200e-6))

    with pytest.raises(ValueError, match="no two-qubit gate"):
        card_from_chip({**per_qubit, "pairs": {}}, "ibm_test", None)


def _full_profile_per_qubit() -> dict[str, Any]:
    """Two chip qubits' calibration values, different enough to tell apart.

    Returns:
        Values as :meth:`ChipChannels.from_calibration` reads them, with the
        start-up and readout errors a full-profile card uses.
    """

    return {
        "qubits": [3, 4],
        "t1": [100e-6, 300e-6],
        "t2": [80e-6, 120e-6],
        "gate_error_1q": [2e-4, 4e-4],
        "gate_time_1q": [30e-9, 40e-9],
        "pairs": {"3-4": {"gate_error_2q": 5e-3, "gate_time_2q": 70e-9}},
        "init_error": [1e-3, 2e-3],
        "prob_meas1_prep0": [0.01, 0.03],
        "prob_meas0_prep1": [0.02, 0.05],
    }


def test_full_profile_card_keeps_each_qubits_own_numbers() -> None:
    """``calibration_full`` gives every qubit and pair its own channel, start-up and readout."""

    from src.noise.calibration_card import card_from_chip
    from src.noise.device_card import (
        gate_duration_ns,
        gate_error_probability,
        readout_error_probabilities,
        start_up_error_probability,
    )

    card = card_from_chip(
        _full_profile_per_qubit(),
        "ibm_test",
        "2026-11-06T12:00:00Z",
        per_qubit_detail=True,
    )

    assert card["name"] == "calibration_full_ibm_test_2026-11-06"
    # each qubit's own sx error (average -> process error * 3 / 2) and duration
    assert gate_error_probability(card, "h", [0]) == pytest.approx(2e-4 * 1.5)
    assert gate_error_probability(card, "h", [1]) == pytest.approx(4e-4 * 1.5)
    assert gate_duration_ns(card, "x", [1]) == pytest.approx(40.0)
    # cx in each direction: the pair's cz plus two sx on that direction's target
    for control, target, error_1q, time_1q in ((0, 1, 4e-4, 40.0), (1, 0, 2e-4, 30.0)):
        error_cx = 1 - (1 - 5e-3) * (1 - error_1q) ** 2
        slots = [control, target]
        assert gate_error_probability(card, "cx", slots) == pytest.approx(
            error_cx * 5 / 4
        )
        assert gate_duration_ns(card, "cx", slots) == pytest.approx(70.0 + 2 * time_1q)
    with pytest.raises(KeyError, match="not wired together"):
        gate_error_probability(card, "cx", [0, 2])
    # idle per qubit: X decays with that qubit's own T2
    per_slot_idle = card["per_slot"]["idle"]
    assert per_slot_idle[0]["100.0"]["X"] == pytest.approx(math.exp(-100e-9 / 80e-6))
    assert per_slot_idle[1]["100.0"]["X"] == pytest.approx(math.exp(-100e-9 / 120e-6))
    assert start_up_error_probability(card, 1) == pytest.approx(2e-3)
    assert readout_error_probabilities(card, 1) == pytest.approx((0.03, 0.05))
    # the median entries are kept, and without a slot they are what is used
    assert gate_error_probability(card, "h") == pytest.approx(3e-4 * 1.5)
    json.dumps(card)

    # an ordinary card has no start-up or readout error
    median = card_from_chip(_full_profile_per_qubit(), "ibm_test", None)
    assert "per_slot" not in median
    assert start_up_error_probability(median, 0) == 0.0
    assert readout_error_probabilities(median, 0) == (0.0, 0.0)


def test_full_profile_p_fail_counts_each_qubit_start_up_and_readout() -> None:
    """p_fail on a per-qubit card uses each gate's own qubits, start-up and readout.

    Wire 0 runs ``h`` (0-30 ns) then a ``cx`` 0->1 (40-180 ns, once wire 1's
    ``x`` ends at 40 ns); wire 0 waits 10 ns for it. Only wire 1 is measured.
    """

    from src.noise.calibration_card import card_from_chip
    from src.noise.device_card import gate_error_probability, idle_error_probability

    card = card_from_chip(
        _full_profile_per_qubit(), "ibm_test", None, per_qubit_detail=True
    )
    first, second = object(), object()
    schedule = CompiledSchedule(
        per_gate={
            id(first): [ChipGate("h", [0], [0]), ChipGate("x", [1], [1])],
            id(second): [ChipGate("cx", [0, 1], [0, 1])],
        },
        final_slot=[0, 1],
    )

    timeline = card_timeline(schedule, card, n_wires=2)
    assert timeline.idle_before[id(second)] == pytest.approx({0: 10.0})
    assert timeline.idle_slot_before[id(second)] == {0: 0}
    assert timeline.makespan_ns == pytest.approx(40.0 + 150.0)

    metrics = hardware_metrics(timeline, card, measured_wires=[1])
    success = (
        (1 - gate_error_probability(card, "h", [0]))
        * (1 - gate_error_probability(card, "x", [1]))
        * (1 - gate_error_probability(card, "cx", [0, 1]))
        * (1 - idle_error_probability(card, 10.0, 0))
        * (1 - 1e-3)
        * (1 - 2e-3)  # both qubits' start-up error
        * (1 - 0.5 * (0.03 + 0.05))  # only wire 1 is read out, on qubit 1
    )
    assert metrics["p_fail"] == pytest.approx(1 - success)
    assert metrics["n_entanglers"] == 1.0


def test_scaling_a_card_scales_every_error_source() -> None:
    """--noise_scale multiplies gate, idle, start-up and readout error; durations stay."""

    from src.noise.calibration_card import card_from_chip
    from src.noise.device_card import (
        gate_duration_ns,
        gate_error_probability,
        readout_error_probabilities,
        scale_device_card,
        start_up_error_probability,
    )

    card = card_from_chip(
        _full_profile_per_qubit(), "ibm_test", None, per_qubit_detail=True
    )
    scaled = scale_device_card(card, scale=5.0)

    assert scaled["name"] == f"{card['name']}_x5"
    assert scaled["noise_scale"] == 5.0 and not scaled["depolarized"]
    for gate, slots in (("h", [0]), ("x", [1]), ("cx", [0, 1]), ("cx", [1, 0])):
        assert gate_error_probability(scaled, gate, slots) == pytest.approx(
            5 * gate_error_probability(card, gate, slots)
        )
        assert gate_duration_ns(scaled, gate, slots) == gate_duration_ns(
            card, gate, slots
        )
    assert idle_error_probability(scaled, 100.0, 0) == pytest.approx(
        5 * idle_error_probability(card, 100.0, 0), rel=1e-3
    )
    assert start_up_error_probability(scaled, 1) == pytest.approx(
        5 * start_up_error_probability(card, 1)
    )
    assert readout_error_probabilities(scaled, 1) == pytest.approx(
        tuple(5 * p for p in readout_error_probabilities(card, 1))
    )
    # the original card is untouched, and scale 1 is a plain copy
    assert scale_device_card(card) == card
    assert "noise_scale" not in card

    with pytest.raises(ValueError, match="non-negative"):
        scale_device_card(card, scale=-1.0)
    with pytest.raises(ValueError, match="must stay below 1"):
        scale_device_card(card, scale=1e4)


def test_depolarizing_a_card_keeps_each_gates_total_error() -> None:
    """--noise_depolarize spreads each gate's error evenly and leaves the rest alone."""

    from src.noise.calibration_card import card_from_chip
    from src.noise.device_card import (
        gate_error_probability,
        readout_error_probabilities,
        scale_device_card,
    )

    card = card_from_chip(
        _full_profile_per_qubit(), "ibm_test", None, per_qubit_detail=True
    )
    flat = scale_device_card(card, depolarize=True)

    assert flat["name"] == f"{card['name']}_depol"
    for gate, slots in (("h", [0]), ("cx", [0, 1])):
        assert gate_error_probability(flat, gate, slots) == pytest.approx(
            gate_error_probability(card, gate, slots)
        )
    cx = flat["per_slot"]["gates"]["cx"]["0-1"]["pauli_error"]
    errors = [p for label, p in cx.items() if label != "II"]
    assert len(errors) == 15 and max(errors) == pytest.approx(min(errors))
    assert flat["per_slot"]["idle"] == card["per_slot"]["idle"]
    assert readout_error_probabilities(flat, 0) == readout_error_probabilities(card, 0)


def test_scale_and_depolarize_flags_reach_the_card(tmp_path: Path) -> None:
    """The flags transform the card a run builds, and need a card to act on.

    Args:
        tmp_path: Where the fake chip's calibration is saved.
    """

    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from src.noise.calibration.backends import (
        fetch_raw_calibration,
        save_raw_calibration,
    )

    raw = fetch_raw_calibration(fake_provider.FakeTorino())
    calibration = str(save_raw_calibration(raw, tmp_path / "calibration"))
    model = PennyLaneNoiseModel.from_args(
        _parse(
            [
                "--noise_device_card",
                "calibration",
                "--noise_calibration",
                calibration,
                "--noise_qubits",
                "0,1",
                "--noise_scale",
                "2",
                "--noise_depolarize",
            ]
        )
    )
    assert model.device_card["name"].endswith("_x2_depol")
    assert model.device_card["noise_scale"] == 2.0 and model.device_card["depolarized"]

    with pytest.raises(ValueError, match="give --noise_device_card"):
        PennyLaneNoiseModel.from_args(_parse(["--noise_scale", "2"]))


def test_full_profile_card_runs_alike_on_both_targets(tmp_path: Path) -> None:
    """--noise_device_card calibration_full simulates the same noise on both targets.

    It adds start-up and readout error, so its output differs from the
    median card's on the same chip qubits.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from src.noise.calibration.backends import (
        fetch_raw_calibration,
        save_raw_calibration,
    )

    raw = fetch_raw_calibration(fake_provider.FakeTorino())
    calibration = str(save_raw_calibration(raw, tmp_path / "calibration"))

    def settings(card: str) -> dict[str, Any]:
        """The genome noise settings for a calibration-built card on qubits 0-1.

        Args:
            card: ``"calibration"`` or ``"calibration_full"``.

        Returns:
            The ``noise_*`` settings.
        """
        model = PennyLaneNoiseModel.from_args(
            _parse(
                [
                    "--noise_device_card",
                    card,
                    "--noise_calibration",
                    calibration,
                    "--noise_qubits",
                    "0,1",
                ]
            )
        )
        return model.to_hyperparameters()

    full = settings("calibration_full")
    assert full["noise_device_card"]["model"] == "ibm_calibration_per_qubit"
    assert len(full["noise_device_card"]["per_slot"]["readout"]) == 2

    pennylane = _quantum_probs("pennylane", hyperparameters=full)
    qiskit = _quantum_probs("qiskit", hyperparameters=full)
    median = _quantum_probs("pennylane", hyperparameters=settings("calibration"))

    assert qiskit == pytest.approx(pennylane, abs=1e-6)
    assert not np.allclose(pennylane, median)

    with pytest.raises(ValueError, match="builds the card from a chip"):
        PennyLaneNoiseModel.from_args(
            _parse(["--noise_device_card", "calibration_full"])
        )


def test_calibration_card_flag_builds_rates_and_wiring_from_a_chip(
    tmp_path: Path,
) -> None:
    """--noise_device_card calibration uses the chip's numbers and its wiring.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from src.noise.calibration.backends import (
        fetch_raw_calibration,
        save_raw_calibration,
    )

    raw = fetch_raw_calibration(fake_provider.FakeTorino())
    calibration = str(save_raw_calibration(raw, tmp_path / "calibration"))

    model = PennyLaneNoiseModel.from_args(
        _parse(
            [
                "--noise_device_card",
                "calibration",
                "--noise_calibration",
                calibration,
                "--noise_qubits",
                "0,1,2",
            ]
        )
    )

    card = model.device_card
    assert model.noise_type == "device_card"
    assert card["model"] == "ibm_calibration"
    assert card["calibration"]["qubits"] == [0, 1, 2]
    assert card["wired_pairs"] == [[0, 1], [1, 2]]
    json.dumps(card)

    with pytest.raises(ValueError, match="builds the card from a chip"):
        PennyLaneNoiseModel.from_args(_parse(["--noise_device_card", "calibration"]))

    # a 4-qubit circuit wired onto 3 chip qubits stops at start-up, not mid-run
    from src.noise.pennylane_noise_model import noise_hyperparameters_from_args

    short = _parse(
        [
            "--noise_device_card",
            "calibration",
            "--noise_calibration",
            calibration,
            "--noise_qubits",
            "0,1,2",
        ]
    )
    short.input_qubits, short.output_qubits = 4, 2
    with pytest.raises(ValueError, match="lists 3 qubits but each circuit has 4"):
        noise_hyperparameters_from_args(short)


def _card_settings(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """Device-card ``noise_*`` genome settings for the unit card.

    Args:
        tmp_path: Where to write the card.
        **overrides: Settings to replace, e.g. ``noise_idle=False``.

    Returns:
        The settings.
    """

    model = PennyLaneNoiseModel.from_args(
        _parse(["--noise_device_card", str(_write_card(tmp_path))])
    )
    settings = model.to_hyperparameters()
    settings.update(overrides)
    return settings


def test_device_card_noise_matches_across_targets(tmp_path: Path) -> None:
    """Card noise recorded on a genome gives the same output on both targets.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    settings = _card_settings(tmp_path)

    noiseless = _quantum_probs("pennylane")
    pennylane = _quantum_probs("pennylane", hyperparameters=settings)
    qiskit = _quantum_probs("qiskit", hyperparameters=settings)

    assert not np.allclose(pennylane, noiseless)
    assert qiskit == pytest.approx(pennylane, abs=1e-6)


def test_idle_noise_changes_the_output(tmp_path: Path) -> None:
    """Turning idle noise off removes some noise but keeps the gate noise.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    noiseless = _quantum_probs("pennylane")
    with_idle = _quantum_probs("pennylane", hyperparameters=_card_settings(tmp_path))
    without_idle = _quantum_probs(
        "pennylane", hyperparameters=_card_settings(tmp_path, noise_idle=False)
    )

    assert not np.allclose(without_idle, noiseless)
    distance_with = np.abs(with_idle - noiseless).sum()
    distance_without = np.abs(without_idle - noiseless).sum()
    assert not math.isclose(distance_with, distance_without)


def test_every_card_gate_is_charged(tmp_path: Path) -> None:
    """The model inserts one channel per noisy card gate and per positive wait.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    import pennylane as qml

    genome = _build_genome("pennylane", _card_settings(tmp_path))
    model = PennyLaneNoiseModel.from_hyperparameters(genome.hyperparameters)
    model.begin_circuit(genome)
    timeline = model._card_timeline

    with qml.queuing.AnnotatedQueue() as queue:
        model.after_input_encoding(genome.input_indexes)
        for gate in genome.gates:
            if gate.enabled:
                wires = gate.get_pennylane_wires(genome.qubits)
                model.before_gate(wires, gate)
                model.after_gate(wires, gate)
        model.before_measurement(genome.output_indexes)

    noisy_gates = sum(gate.name != "rz" for gate in timeline.gates)
    waits = sum(len(waits) for waits in timeline.idle_before.values()) + sum(
        wait > 1e-9 for wait in timeline.idle_at_end
    )
    assert len(queue.queue) == noisy_gates + waits


def test_multi_objective_fitness_adds_hardware_keys(tmp_path: Path) -> None:
    """classification_moo records the card's p_fail, duration and cx count.

    Args:
        tmp_path: pytest per-test temporary directory (auto-removed).
    """

    from src.examples.classification_moo import hardware_fitness, parse_objectives

    noisy = _build_genome("pennylane", _card_settings(tmp_path))
    metrics = hardware_fitness(noisy)

    assert set(metrics) == {"p_fail", "total_time_ns", "n_entanglers"}
    assert 0.0 < metrics["p_fail"] < 1.0
    assert metrics["total_time_ns"] > 0.0
    assert hardware_fitness(_build_genome("pennylane")) == {}

    parsed = parse_objectives(["loss", "p_fail", "total_time_ns:1"])
    assert [o.name for o in parsed] == ["loss", "p_fail", "total_time_ns"]


def test_hardware_objectives_need_a_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Choosing p_fail without --noise_device_card stops before any work.

    Args:
        monkeypatch: Used to set the command line.
    """

    import sys

    from src.examples import classification_moo

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "classification_moo",
            "--dataset",
            "iris",
            "--input_qubits",
            "4",
            "--output_qubits",
            "2",
            "-ms",
            "uniform",
            "1",
            "3",
            "-ps",
            "uniform",
            "5",
            "5",
            "--objectives",
            "loss",
            "p_fail",
            "--out_dir",
            "unused",
            "nsga2",
        ],
    )
    with pytest.raises(SystemExit):
        classification_moo.main()
