"""
The following dict provides information about all the possible gates that can
be applied to a QuantumCircuit.

The key for an entry is the method name to be used on the QuantumCircuit object.
 * 'name' for an entry is a long form name for the gate.
 * if 'parameters' is present, it specifies the parameter names taken by the gate
    method. These need to be in the same order that the gate method accepts these
    arguments (which typically come before any qubit arguments).
 * 'qubits' specfies the qubit argument names. These need to be in the same order
    as the game method that accepts them (and they typically come after any
    qubit arguments).
"""

from __future__ import annotations

import argparse
import math
import random

from loguru import logger


def _positive_period(period: object, gate_name: str, parameter_name: str) -> float:
    """Returns ``period`` as a positive finite float.

    Args:
        period: The declared period, in radians.
        gate_name: Gate name, used in the error message.
        parameter_name: Parameter name, used in the error message.

    Returns:
        ``period`` as a float.

    Raises:
        ValueError: If ``period`` is not a positive finite real number.
    """

    if isinstance(period, bool):
        raise ValueError(
            f"parameter period for '{gate_name}' parameter '{parameter_name}' "
            f"must be a positive finite number or None, but found {period!r}"
        )
    try:
        number = float(period)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"parameter period for '{gate_name}' parameter '{parameter_name}' "
            f"must be a positive finite number or None, but found {period!r}"
        ) from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(
            f"parameter period for '{gate_name}' parameter '{parameter_name}' "
            f"must be a positive finite number or None, but found {period!r}"
        )
    return number


def _finite_real(value: object, description: str) -> float:
    """Returns ``value`` as a finite float.

    Args:
        value: A real number or a real numpy scalar.
        description: What ``value`` is, used in the error message.

    Returns:
        ``value`` as a finite float.

    Raises:
        ValueError: If ``value`` is not a finite real number.
    """

    if isinstance(value, bool):
        raise ValueError(f"{description} {value!r} is not a finite real number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{description} {value!r} is not a finite real number"
        ) from error
    if not math.isfinite(number):
        raise ValueError(f"{description} {value!r} is not a finite real number")
    return number


def _parameter_periods(
    gate_name: str,
    parameters: list[str],
    parameter_periods: dict[str, float | None] | None,
) -> dict[str, float | None]:
    """Copies and checks a gate's parameter-period map.

    Args:
        gate_name: Gate name, used in the error message.
        parameters: Parameter names, in the order the gate accepts them.
        parameter_periods: Declared periods. ``None`` is an empty map.

    Returns:
        A new dict whose keys are ``parameters`` in that order. Values are positive
        finite periods or ``None``.

    Raises:
        ValueError: If the map does not name exactly ``parameters``, or a period is
            not ``None`` or a positive finite number.
    """

    supplied = {} if parameter_periods is None else dict(parameter_periods)
    declared = list(parameters)
    if set(supplied) != set(declared):
        raise ValueError(
            f"parameter periods for '{gate_name}' must match parameters {declared}, "
            f"but found {sorted(supplied)}"
        )
    return {
        parameter_name: (
            None
            if supplied[parameter_name] is None
            else _positive_period(supplied[parameter_name], gate_name, parameter_name)
        )
        for parameter_name in declared
    }


class GateSpecification:
    def __init__(
        self,
        name: str,
        qubits: list[str],
        parameters: list[str] = [],
        needs_validation: bool = False,
        pennylane_op: str | None = None,
        cnot_count: int = 0,
        rot_count: int = 0,
        parameter_periods: dict[str, float | None] | None = None,
    ) -> None:
        """
        Initializes a gate specification object which tracks the qiskit method name, formal name,
        input/control/target qubits, parameter names and if we need to further validate it before being used.

        Args:
            name: is a formal full name for the gate
            qubits: is a list of the qubit arguments to the qiskit method
            parameters: is a list of the parameter names for the non-qubit arguments to the qiskit method
            needs_validation: can be set to true for a gate method we know exists but we have not yet validated
                how to use it correctly, so it will be turned off for testing and the EXAQC algorithm.
            pennylane_op: method name in pennylane
            cnot_count: how many CNOT (two-qubit entangling) operations this gate costs once decomposed
                into a hardware-native basis. Zero for gates that need no entangling operation. This is
                decomposition cost, not the gate's own arity -- e.g. a controlled rotation is one gate but
                decomposes into two CNOTs. Used by :mod:`src.circuits.gate_complexity` to score circuit
                complexity.
            rot_count: how many parameterized rotation operations this gate costs once decomposed into a
                hardware-native basis. Like ``cnot_count`` this is decomposition cost rather than the number
                of parameters the gate itself accepts -- e.g. ``crx`` takes one parameter but decomposes into
                two rotations.
            parameter_periods: period of each entry in ``parameters``, in radians. A positive finite
                number is an angular period. ``None`` means this coordinate is not wrapped as an
                independent angle, so it must not be sampled or wrapped. Keys must match
                ``parameters`` exactly. There is no default period:
                a parameterized gate that omits this map is an error. A gate with no parameters takes
                ``None`` or an empty map.

        Returns:
            None.

        Raises:
            ValueError: If ``parameter_periods`` does not name exactly ``parameters``, or a period is not
                ``None`` or a positive finite number.
        """

        self.name = name
        self.qubits = qubits
        self.parameters = parameters
        self.needs_validation = needs_validation
        self.pennylane_op = pennylane_op
        self.cnot_count = cnot_count
        self.rot_count = rot_count
        self.parameter_periods = _parameter_periods(name, parameters, parameter_periods)

        # this will be set when when the GateSpecification is added to a
        # GateSpecifications object in the __setitem__ method.
        self.method_name = None

        self.input_qubit_indexes = []
        self.output_qubit_indexes = []

        for i, qubit in enumerate(self.qubits):
            if "control_" in qubit:
                self.input_qubit_indexes.append(i)
            elif "target_" in qubit:
                # target (output) qubits are also inputs
                self.input_qubit_indexes.append(i)
                self.output_qubit_indexes.append(i)
            else:
                # qubit is both an input and output
                self.input_qubit_indexes.append(i)
                self.output_qubit_indexes.append(i)

    def __str__(self) -> str:
        """
        Returns:
            A human readable string of this gate
        """

        return f"'{self.name}' : {self.method_name}(qubits={self.qubits}, params={self.parameters})"

    @property
    def n_qubits(self) -> int:
        """Number of qubits this gate acts on (control + target)."""
        return len(self.qubits)

    @property
    def pl_qubits(self) -> list[str]:
        """
        For PennyLane, all gates take a single 'wires' argument at runtime.
        """
        return ["wires"]

    def get_parameter_period(self, name: str) -> float | None:
        """Returns the period of one parameter.

        Args:
            name: Parameter name. It must be one of ``parameters``.

        Returns:
            The period in radians, or ``None`` when the coordinate is not an angle.

        Raises:
            ValueError: If ``name`` is not a parameter of this gate.
        """

        if name not in self.parameter_periods:
            raise ValueError(f"'{self.name}' has no parameter '{name}'")
        return self.parameter_periods[name]

    def sample_parameter(self, name: str) -> float:
        """Draws one angle uniformly from the parameter's fundamental domain.

        The draw is ``random.uniform(-T/2, T/2)`` followed by :meth:`wrap_parameter`,
        so a sample that lands on the upper endpoint is folded to ``-T/2``. This uses
        the global ``random`` generator, the same one gate initialization already uses.

        Args:
            name: Parameter name.

        Returns:
            A value in ``[-T/2, T/2)``.

        Raises:
            ValueError: If ``name`` is unknown or the parameter has no angular period.
        """

        period = self.get_parameter_period(name)
        if period is None:
            raise ValueError(
                f"'{self.name}' parameter '{name}' has no angular period to sample"
            )
        half = period / 2.0
        return self.wrap_parameter(name, random.uniform(-half, half))

    def wrap_parameter(self, name: str, value: float) -> float:
        """Folds an angle into the half-open fundamental domain.

        Uses :func:`math.remainder`, whose result lies in ``[-T/2, T/2]``. Only
        the exact positive endpoint ``+T/2`` is mapped to ``-T/2``, so the image
        is ``[-T/2, T/2)``. ``W_T(T/2) = -T/2`` and ``W_T(T) = 0``. A value just
        below ``+T/2`` is left unchanged. A tolerance around that boundary would
        flip the sign of a shortest step that is still shorter than half a period.

        Args:
            name: Parameter name.
            value: Angle in radians. Numpy scalars are accepted.

        Returns:
            The wrapped angle.

        Raises:
            ValueError: If ``name`` is unknown, the parameter has no angular period,
                or ``value`` is not a finite real number.
        """

        period = self.get_parameter_period(name)
        if period is None:
            raise ValueError(
                f"'{self.name}' parameter '{name}' has no angular period to wrap"
            )
        number = _finite_real(value, f"'{self.name}' parameter '{name}'")
        half = period / 2.0
        wrapped = math.remainder(number, period)
        if wrapped == half:
            return -half
        return wrapped

    def parameter_displacement(self, name: str, origin: float, other: float) -> float:
        """Returns the signed shortest step from ``origin`` to ``other``.

        ``D_T(origin, other) = W_T(other - origin)``, in ``[-T/2, T/2)``. The two
        directions at exactly half a period are the same length; this picks the
        negative one, ``-T/2``, because that is where :meth:`wrap_parameter` puts
        the positive boundary. Averaging these displacements is anchored to
        ``origin``. It is not a circular mean that stays the same if a different
        parent is chosen as the reference.

        Args:
            name: Parameter name.
            origin: The reference angle, in radians.
            other: The angle to reach, in radians.

        Returns:
            The signed displacement in ``[-T/2, T/2)``.

        Raises:
            ValueError: If ``name`` is unknown, the parameter has no angular period,
                or either angle is not a finite real number.
        """

        start = _finite_real(origin, f"'{self.name}' parameter '{name}' origin")
        end = _finite_real(other, f"'{self.name}' parameter '{name}' other")
        return self.wrap_parameter(name, end - start)


class GateSpecifications:
    def __init__(self, target: str):
        """
        Constructs gate specifications for either qiskit or pennylane

        Args:
            target: should be either 'qiskit' or 'pennylane', specifying which
                target framework these are for.
        """

        if target not in ["qiskit", "pennylane"]:
            logger.error(
                f"ERROR: target framework '{target}' was neither 'qiskit' nor 'pennylane'"
            )
            exit(1)

        self.target = target

        self.specifications = {}

    @staticmethod
    def initialize_parser(parser: argparse.ArgumentParser) -> None:
        """Adds the gate-specification command-line arguments to a parser.

        Every entry point that evolves circuits picks a backend framework and
        may restrict the allowed gate set; this registers those flags once
        (mirroring :meth:`~src.evolution.exaqc.EXAQC.initialize_parser`) so the
        entry points stay in sync. :meth:`from_args` turns the parsed values
        into the concrete :class:`GateSpecifications`.

        Args:
            parser: The parser to add the arguments to.

        Returns:
            None. Mutates ``parser`` by adding ``--target`` and ``--use_only``.
        """

        parser.add_argument(
            "--target",
            type=str,
            choices=["pennylane", "qiskit"],
            default="pennylane",
            help="Quantum backend used to build and simulate the evolved circuits.",
        )

        parser.add_argument(
            "--use_only",
            type=str,
            nargs="+",
            default=None,
            help=(
                "Restrict the search to only these gate method names (e.g. 'cx "
                "ry rz'); a name the backend does not have is an error. When "
                "omitted, every gate the backend supports is used."
            ),
        )

    @staticmethod
    def from_args(args: argparse.Namespace) -> GateSpecifications:
        """Builds the backend :class:`GateSpecifications` from parsed arguments.

        Selects the gate set for the requested backend (``--target``) and, when
        ``--use_only`` is given, filters it down to just those gate methods via
        :meth:`use_only`.

        Args:
            args: Parsed arguments carrying ``target`` and ``use_only`` (as added
                by :meth:`initialize_parser`).

        Returns:
            The selected (and optionally filtered) :class:`GateSpecifications`.
        """

        # Imported lazily: the backend gate-set modules import this class, so a
        # module-level import here would be circular.
        from src.circuits.pennylane_gate_specifications import (
            pennylane_gate_specifications,
        )
        from src.circuits.qiskit_gate_specifications import (
            qiskit_gate_specifications,
        )

        gate_specifications = (
            pennylane_gate_specifications
            if args.target == "pennylane"
            else qiskit_gate_specifications
        )

        if args.use_only:
            gate_specifications = gate_specifications.use_only(args.use_only)

        return gate_specifications

    def use_only(self, allowed_methods: list[str]) -> GateSpecifications:
        """Creates a new GateSpecifications holding only the named gate methods.

        Every name must be a gate this backend has: an unknown one (a typo such
        as ``cnot`` for ``cx``) is an error rather than silently dropped, which
        would otherwise leave the search with a smaller gate set than asked for.

        Args:
            allowed_methods: The gate method names for the gates to be kept
                and used.

        Returns:
            A new GateSpecifications for the same target with only those gates.

        Raises:
            ValueError: If any name in ``allowed_methods`` is not a gate of this
                backend.
        """

        unknown = [name for name in allowed_methods if name not in self.specifications]
        if unknown:
            raise ValueError(
                f"unknown gate name(s) for the {self.target} backend: "
                f"{' '.join(unknown)} (available: {' '.join(sorted(self.specifications))})"
            )

        new_specs = GateSpecifications(self.target)

        for method_name, specs in self.specifications.items():
            if method_name in allowed_methods:
                new_specs[method_name] = specs

        return new_specs

    def __setitem__(self, method_name: str, gate_specification: GateSpecification):
        """
        Adds a new gate specification to this dict of gate specifications.

        Args:
            method_name: is the qiskit method name for applying this gate to a QuantumCircuit
            gate_specification: is the GateSpecifcation object containing all the information.
        """

        gate_specification.method_name = method_name
        self.specifications[method_name] = gate_specification

    def __getitem__(self, method_name: str) -> GateSpecification:
        """
        Gets a gate specification from this dict of gate specifications.

        Args:
            method_name: is the qiskit method name for applying this gate to a QuantumCircuit

        Returns:
            The GateSpecification for the given qiskit method name
        """

        return self.specifications[method_name]

    def keys(self) -> list[str]:
        """
        Returns:
            All the gate method names (all the keys) of the specifications dict
        """

        return self.specifications.keys()

    def values(self) -> list[str]:
        """
        Returns:
            All the GateSpecifications (all the values) of the specifications dict
        """

        return self.specifications.values()

    def items(self) -> tuple[str, GateSpecification]:
        """
        Returns:
            The items listing for the dict of gate specifications.
        """

        return self.specifications.items()
