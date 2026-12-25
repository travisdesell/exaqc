"""Replay one RL child under the inheritance study's local training arms.

The search comparison is not reproduced here. By default this tool trains the
archived child's birth policy. The parent-weight arms overwrite that policy
for the carrier comparison, and the state arms start from fresh or inherited
Adam state.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch
from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.evolution.learning_inheritance import clone_complete_genome as clone_genome
from src.evolution.optimizer_inheritance import (
    apply_state_variant,
    transfer_optimizer_state,
)
from src.evolution.policy_diagnostics import (
    disruption_score,
    mean_actions,
    sampled_policy_kl,
)
from src.objectives.reinforcement_learning_objective import (
    ReinforcementLearningObjective,
    build_trainer,
    make_environment,
)
from src.utils.genome_archive import GenomeArchive, resolve_archive_path

WEIGHT_ARMS: tuple[str, ...] = (
    "child_birth",
    "parent_birth",
    "learned_angles",
    "learned_classical",
    "learned_both",
)
STATE_ARMS: tuple[str, ...] = (
    "fresh",
    "full",
    "reset_step",
    "second_moment",
    "warmup",
)


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line parser for local inheritance replay.

    Returns:
        The configured parser.
    """

    parser = argparse.ArgumentParser(
        description="Replay one RL child under weight-inheritance and Adam-state arms."
    )
    parser.add_argument(
        "--archive", required=True, help="Run directory or genomes.sqlar."
    )
    parser.add_argument(
        "--parent", type=int, required=True, help="Parent genome number."
    )
    parser.add_argument("--child", type=int, required=True, help="Child genome number.")
    parser.add_argument(
        "--weight_arm",
        choices=WEIGHT_ARMS,
        default="child_birth",
        help=(
            "Which weights the child starts from. 'child_birth' keeps the "
            "archived child's birth policy. The other arms overwrite that "
            "policy with a parent snapshot for the carrier comparison."
        ),
    )
    parser.add_argument(
        "--state_arm",
        choices=STATE_ARMS,
        default="fresh",
        help="Which Adam state the child starts with.",
    )
    parser.add_argument(
        "--match_first_step",
        action="store_true",
        help="Scale a fresh-Adam control so its first-step norm matches the inherited-state arm.",
    )
    parser.add_argument(
        "--output_json",
        default=None,
        help="Optional path to write the replay report.",
    )
    return parser


def _selected_dict(reader: GenomeArchive, genome_number: int) -> dict[str, Any]:
    """Loads the selected phenotype of an archived genome.

    Args:
        reader: The open archive.
        genome_number: The genome to load.

    Returns:
        The learned checkpoint when one exists, otherwise the heritable genome.
    """

    if reader.has_learned_checkpoint(genome_number):
        return reader.get_learned_checkpoint(genome_number)
    return reader.get_genome_dict(genome_number)


def _apply_weight_arm(
    child: CircuitGenome,
    parent_birth: CircuitGenome,
    parent_learned: CircuitGenome,
    arm: str,
) -> None:
    """Writes one replay start onto ``child``.

    Args:
        child: The child whose architecture is kept.
        parent_birth: The parent at birth.
        parent_learned: The parent's selected phenotype.
        arm: One of :data:`WEIGHT_ARMS`.

    Returns:
        None. Mutates ``child``'s classical stages and gate angles, unless
        ``arm`` is ``child_birth``, which leaves the archived birth policy
        unchanged.
    """

    if arm == "child_birth":
        return
    if arm == "parent_birth":
        source_classical = parent_birth
        source_angles = parent_birth
    elif arm == "learned_angles":
        source_classical = parent_birth
        source_angles = parent_learned
    elif arm == "learned_classical":
        source_classical = parent_learned
        source_angles = parent_birth
    else:
        source_classical = parent_learned
        source_angles = parent_learned

    if source_classical.encoder is not None:
        child.encoder = source_classical.encoder.copy()
    if source_classical.decoder is not None:
        child.decoder = source_classical.decoder.copy()
    parent_angles = {
        gate.innovation_number: gate.parameters.copy() for gate in source_angles.gates
    }
    for gate in child.gates:
        if gate.innovation_number in parent_angles:
            gate.parameters = parent_angles[gate.innovation_number].copy()


def _first_step_norm(
    genome: CircuitGenome,
    objective: ReinforcementLearningObjective,
    inherited_state: dict[str, Any] | None,
    learning_rate: float,
) -> float:
    """Measures the first Adam-step parameter change on one diagnostic update.

    Args:
        genome: The child at the replay start.
        objective: The RL objective.
        inherited_state: Optional inherited optimizer checkpoint.
        learning_rate: Adam learning rate for this measurement.

    Returns:
        The L2 change of all trainable parameters after one update.
    """

    probe = clone_genome(genome)
    probe.initialize_model()
    before = probe.clone_state_dict()
    probe.hyperparameters = dict(probe.hyperparameters or {})
    probe.hyperparameters["learning_rate"] = learning_rate
    probe.hyperparameters["episodes"] = 1
    probe.hyperparameters["optimizer_inheritance"] = (
        "adam" if inherited_state is not None else "fresh"
    )
    if inherited_state is not None:
        probe.metadata["inherited_optimizer_state"] = inherited_state
        probe.inherited_optimizer_state = inherited_state
    objective.trainer.train(probe, objective.environment)
    after = probe.clone_state_dict()
    squared = 0.0
    for name, tensor in before.items():
        delta = (after[name] - tensor).reshape(-1)
        squared += float(torch.sum(delta * delta).item())
    return squared**0.5


def replay_child(
    archive_path: str,
    parent_number: int,
    child_number: int,
    weight_arm: str,
    state_arm: str,
    match_first_step: bool,
) -> dict[str, Any]:
    """Trains one archived child under the requested replay arms.

    Args:
        archive_path: A run directory or ``genomes.sqlar``.
        parent_number: The parent genome.
        child_number: The child genome.
        weight_arm: Which learned weights to start from.
        state_arm: Which Adam state to start with.
        match_first_step: Whether to match a fresh-Adam control on first-step
            size.

    Returns:
        The replay report.
    """

    resolved = resolve_archive_path(archive_path)
    with GenomeArchive.open_readonly(resolved) as reader:
        parent_birth_dict = reader.get_birth_checkpoint(
            parent_number
        ) or reader.get_genome_dict(parent_number)
        parent_learned_dict = _selected_dict(reader, parent_number)
        child_birth_dict = reader.get_birth_checkpoint(
            child_number
        ) or reader.get_genome_dict(child_number)
        parent_state = reader.get_optimizer_state(parent_number)
        run_info = reader.run_info()

    parent_birth = CircuitGenome.from_dict(parent_birth_dict)
    parent_learned = CircuitGenome.from_dict(parent_learned_dict)
    child = CircuitGenome.from_dict(child_birth_dict)
    _apply_weight_arm(child, parent_birth, parent_learned, weight_arm)
    child.initialize_model()
    parent_learned.initialize_model()

    hyperparameters = dict(child.hyperparameters or {})
    env_name = child.task_target
    if env_name is None:
        raise ValueError("the child does not record its environment")
    environment = make_environment(
        env_name, env_kwargs=hyperparameters.get("env_kwargs") or {}
    )
    trainer = build_trainer(str(hyperparameters.get("algo", "ppo")))
    objective = ReinforcementLearningObjective(environment, trainer)

    observations = run_info.get("frozen_observations") or []
    parent_actions = mean_actions(parent_learned, environment, observations)
    child_actions = mean_actions(child, environment, observations)
    report: dict[str, Any] = {
        "parent": parent_number,
        "child": child_number,
        "weight_arm": weight_arm,
        "state_arm": state_arm,
        "disruption_score": disruption_score(parent_actions, child_actions),
        "sampled_policy_kl": sampled_policy_kl(
            parent_learned, child, environment, observations
        ),
    }

    inherited = None
    if state_arm != "fresh" and state_arm != "warmup" and parent_state is not None:
        transferred, transfer_report = transfer_optimizer_state(
            parent_learned,
            child,
            parent_state,
            generated_by=list(child.metadata.get("generated_by") or []),
            crossover=len(child.metadata.get("parent_genomes") or []) > 1,
        )
        report["optimizer_transfer"] = transfer_report
        if transferred is not None:
            variant = "full" if state_arm == "full" else state_arm
            inherited = apply_state_variant(transferred, variant)

    child.hyperparameters = hyperparameters
    if state_arm == "warmup":
        child.hyperparameters["lr_warmup_updates"] = int(
            hyperparameters.get("lr_warmup_updates") or 10
        )
        child.hyperparameters["optimizer_inheritance"] = "fresh"
    elif inherited is not None:
        child.hyperparameters["optimizer_inheritance"] = "adam"
        child.metadata["inherited_optimizer_state"] = inherited
        child.inherited_optimizer_state = inherited
    else:
        child.hyperparameters["optimizer_inheritance"] = "fresh"

    matched_lr = None
    if match_first_step and inherited is not None:
        inherited_step = _first_step_norm(
            child,
            objective,
            inherited,
            float(hyperparameters.get("learning_rate", 1e-2)),
        )
        fresh_step = _first_step_norm(
            child,
            objective,
            None,
            float(hyperparameters.get("learning_rate", 1e-2)),
        )
        if fresh_step > 0:
            matched_lr = float(hyperparameters.get("learning_rate", 1e-2)) * (
                inherited_step / fresh_step
            )
        report["first_step"] = {
            "inherited": inherited_step,
            "fresh": fresh_step,
            "matched_learning_rate": matched_lr,
        }

    trained = clone_genome(child)
    if matched_lr is not None:
        control = clone_genome(child)
        control.hyperparameters["optimizer_inheritance"] = "fresh"
        control.hyperparameters["learning_rate"] = matched_lr
        control.metadata.pop("inherited_optimizer_state", None)
        objective.trainer.train(control, objective.environment)
        report["matched_fresh_control"] = {
            "birth": control.metadata.get("birth_score")
            or (control.metadata.get("initial_validation_metrics") or {}).get(
                "return_mean"
            ),
            "selected": (control.fitness or {}).get("target_metric"),
        }

    objective.trainer.train(trained, objective.environment)
    report["birth_score"] = (
        trained.metadata.get("initial_validation_metrics") or {}
    ).get("return_mean")
    report["selected_score"] = (
        trained.metadata.get("best_validation_metrics") or {}
    ).get("return_mean")
    report["local_gain"] = (
        None
        if report["birth_score"] is None or report["selected_score"] is None
        else report["selected_score"] - report["birth_score"]
    )
    report["gradient_norms"] = trained.metadata.get("gradient_norms")
    report["parameter_change"] = trained.metadata.get("parameter_change")
    return report


def main() -> None:
    """Runs one replay and logs or writes the report.

    Returns:
        None. Prints the report and optionally writes ``--output_json``.
    """

    parser = build_parser()
    args = parser.parse_args()
    report = replay_child(
        args.archive,
        args.parent,
        args.child,
        args.weight_arm,
        args.state_arm,
        args.match_first_step,
    )
    logger.info("{}", json.dumps(report, indent=2, default=str))
    if args.output_json is not None:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=str)


if __name__ == "__main__":
    main()
