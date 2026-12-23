"""Tests for checkpoint snapshots, child scores, and Adam-state transfer."""

from __future__ import annotations

import pytest
import torch

from src.circuits.circuit import CircuitGenome
from src.evolution.checkpoint_snapshots import (
    stamp_child_scores,
    stamp_parent_scores,
)
from src.evolution.learning_inheritance import (
    clone_complete_genome,
    pack_worker_response,
    unpack_worker_response,
)
from src.evolution.optimizer_inheritance import (
    apply_state_variant,
    require_optimizer_inheritance,
    serialize_optimizer_checkpoint,
    transfer_optimizer_state,
)
from src.evolution.objective import evaluate_genome
from src.examples.replay_inheritance import build_parser as build_replay_parser
from src.examples.rescore_rl import build_parser as build_rescore_parser
from src.objectives.reinforcement_learning_objective import (
    ReinforcementLearningObjective,
)
from src.trainer.ppo_trainer import PPOTrainer
from src.utils.genome_archive import GenomeArchive
from tests.reinforcement_trainer_test_utils import (
    build_rl_genome,
    make_test_environment,
)


def _tiny_genome() -> CircuitGenome:
    """Builds a small PPO genome for snapshot and transfer tests.

    Returns:
        An initialized genome with RL hyperparameters that train for one episode.
    """

    trainer = PPOTrainer()
    genome, n_features = build_rl_genome(
        genome_number=1,
        target="pennylane",
        complexity="minimal",
        encoder_name="linear",
        decoder_name="linear",
        trainer=trainer,
    )
    genome.metadata["n_observation_features"] = n_features
    genome.hyperparameters.update(
        {
            "episodes": 1,
            "eval_episodes": 1,
            "max_steps": 8,
            "rollout_steps": 8,
            "ppo_passes": 1,
            "ppo_minibatch": 4,
            "log_every": 1,
            "eval_seed": 20000,
            "training_seed": 7,
            "improvement_cutoff": 0,
        }
    )
    genome.initialize_model()
    return genome


def _environment_for(genome: CircuitGenome):
    """Builds the test environment sized for ``genome``.

    Args:
        genome: The genome whose encoder input size the environment must match.

    Returns:
        The test environment.
    """

    return make_test_environment(int(genome.metadata["n_observation_features"]))


def test_rl_trainer_records_birth_and_last_snapshots() -> None:
    """Training stores birth, last, and selected weight snapshots."""

    genome = _tiny_genome()
    environment = _environment_for(genome)
    objective = ReinforcementLearningObjective(environment, PPOTrainer())
    evaluate_genome(objective, genome)

    assert "birth" in genome.checkpoint_states
    assert "last" in genome.checkpoint_states
    assert "selected" in genome.checkpoint_states
    assert genome.sidecars["birth_checkpoint"]["metadata"]["checkpoint_role"] == "birth"
    assert genome.sidecars["last_checkpoint"]["metadata"]["checkpoint_role"] == "last"
    assert genome.metadata["birth_score"] is not None
    assert genome.metadata["selected_score"] is not None
    assert "episode_length_mean" in genome.metadata["evaluation_episode_metrics"][0]
    assert genome.metadata["environment_steps"] > 0
    assert "parameter_change" in genome.metadata


def test_parent_and_child_scores_are_stamped() -> None:
    """P comes from the best parent; B, T, and K come from the child's evaluations."""

    parent = _tiny_genome()
    parent.fitness = {"target_metric": 12.0}
    parent.metadata["initial_fitness"] = {"target_metric": 4.0}
    child = clone_complete_genome(parent)
    stamp_parent_scores(child, [parent])
    child.metadata["initial_fitness"] = {"target_metric": 5.0}
    child.metadata["evaluation_episode_metrics"] = [
        {"return_mean": 5.0},
        {"return_mean": 3.0},
    ]
    child.fitness = {"target_metric": 6.0}
    stamp_child_scores(child)

    assert child.metadata["parent_score"] == 12.0
    assert child.metadata["birth_score"] == 5.0
    assert child.metadata["last_score"] == 3.0
    assert child.metadata["selected_score"] == 6.0
    assert child.metadata["local_gain"] == 1.0
    assert child.metadata["parent_change"] == -6.0


def test_archive_stores_birth_and_last_members(tmp_path) -> None:
    """RL evaluation writes birth and last sidecar members beside the genome."""

    genome = _tiny_genome()
    environment = _environment_for(genome)
    objective = ReinforcementLearningObjective(environment, PPOTrainer())
    evaluate_genome(objective, genome)
    archive = GenomeArchive.create(str(tmp_path), arguments={"task": "rl"})
    archive.add_genome(
        genome,
        insertion=1,
        sidecars=genome.sidecars,
    )
    archive.close()

    reader = GenomeArchive.open_readonly(str(tmp_path))
    assert reader.get_birth_checkpoint(1) is not None
    assert reader.get_last_checkpoint(1) is not None
    reader.close()


def test_worker_payload_carries_sidecars() -> None:
    """A Lamarckian worker with sidecars sends a structured payload."""

    genome = _tiny_genome()
    genome.metadata["inheritance_mode"] = "lamarckian"
    genome.sidecars = {"birth_checkpoint": genome.to_dict()}
    payload = pack_worker_response(genome, None)
    restored, checkpoint = unpack_worker_response(payload)
    assert checkpoint is None
    assert "birth_checkpoint" in restored.sidecars


def test_adam_inheritance_rejected_for_baldwinian() -> None:
    """Adam-state inheritance is valid only with Lamarckian weights."""

    with pytest.raises(ValueError, match="lamarckian"):
        require_optimizer_inheritance("adam", "baldwinian")
    with pytest.raises(ValueError, match="lamarckian"):
        require_optimizer_inheritance("adam", "darwinian")
    assert require_optimizer_inheritance("adam", "lamarckian") == "adam"


def test_clone_transfers_adam_state_and_edits_reset_quantum_state() -> None:
    """An unchanged clone keeps state; a changed angle resets the quantum tensor."""

    parent = _tiny_genome()
    environment = _environment_for(parent)
    trainer = PPOTrainer()
    trainer.train(parent, environment)
    checkpoint = serialize_optimizer_checkpoint(parent, parent.optimizer_checkpoint)

    clone = clone_complete_genome(parent)
    transferred, report = transfer_optimizer_state(
        parent, clone, checkpoint, generated_by=["clone"]
    )
    assert transferred is not None
    assert report["transferred"]

    edited = clone_complete_genome(parent)
    edited.gates[0].parameters[next(iter(edited.gates[0].parameters))] += 0.3
    edited_state, edited_report = transfer_optimizer_state(
        parent, edited, checkpoint, generated_by=["mutate_all_weights"]
    )
    quantum_names = [
        name
        for name in (edited_report.get("reset") or {})
        if str(name).startswith("quantum_layer")
    ]
    assert quantum_names
    assert edited_report["reset"][quantum_names[0]] == "quantum_tensor_changed"


def test_crossover_resets_all_state() -> None:
    """The conservative crossover rule resets every tensor."""

    parent = _tiny_genome()
    child = clone_complete_genome(parent)
    transferred, report = transfer_optimizer_state(
        parent,
        child,
        {"tensors": {"encoder.weight": {}}},
        crossover=True,
    )
    assert transferred is None
    assert report["reset"]["*"] == "crossover"


def test_state_variants_change_moments_or_step() -> None:
    """reset_step zeros the counter; second_moment zeros the first moment."""

    checkpoint = {
        "tensors": {
            "encoder.weight": {
                "shape": [1],
                "step": 4,
                "exp_avg": {"shape": [1], "values": [0.5]},
                "exp_avg_sq": {"shape": [1], "values": [0.25]},
            }
        }
    }
    reset = apply_state_variant(checkpoint, "reset_step")
    second = apply_state_variant(checkpoint, "second_moment")
    assert reset["tensors"]["encoder.weight"]["step"] == 0
    assert second["tensors"]["encoder.weight"]["exp_avg"]["values"] == [0.0]
    assert checkpoint["tensors"]["encoder.weight"]["step"] == 4


def test_clone_with_inherited_state_matches_uninterrupted_adam() -> None:
    """Reloading matched Adam state reproduces the next uninterrupted update."""

    from types import SimpleNamespace

    from src.evolution.optimizer_inheritance import apply_inherited_state
    from src.trainer.reinforcement_trainer import _clone_optimizer_state

    genome = _tiny_genome()
    optimizer = torch.optim.Adam(list(genome.parameters()), lr=0.05)
    first_loss = sum(parameter.sum() for parameter in genome.parameters())
    first_loss.backward()
    optimizer.step()
    saved_weights = genome.clone_state_dict()
    saved_state = serialize_optimizer_checkpoint(
        genome, _clone_optimizer_state(optimizer)
    )

    optimizer.zero_grad()
    second_loss = sum(parameter.sum() for parameter in genome.parameters())
    second_loss.backward()
    optimizer.step()
    uninterrupted = genome.clone_state_dict()

    replay = clone_complete_genome(genome)
    replay.initialize_model()
    replay.set_state_dict(saved_weights)
    replay_optimizer = torch.optim.Adam(list(replay.parameters()), lr=0.05)
    apply_inherited_state(
        replay,
        replay_optimizer,
        saved_state,
        SimpleNamespace(optimizer_state_variant="full"),
    )
    replay_optimizer.zero_grad()
    replay_loss = sum(parameter.sum() for parameter in replay.parameters())
    replay_loss.backward()
    replay_optimizer.step()
    replayed = replay.clone_state_dict()

    for name in uninterrupted:
        assert torch.allclose(uninterrupted[name], replayed[name])


def test_new_entry_point_parsers() -> None:
    """The re-score and replay parsers accept their required arguments."""

    rescore = build_rescore_parser().parse_args(
        ["--archive", "run", "--genome_number", "3", "--eval_seed", "1000"]
    )
    assert rescore.eval_episodes == 100
    replay = build_replay_parser().parse_args(
        ["--archive", "run", "--parent", "1", "--child", "2"]
    )
    assert replay.weight_arm == "learned_both"
    assert replay.state_arm == "fresh"
