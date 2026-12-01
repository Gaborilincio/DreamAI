import torch

from train import classify_events
from world_model import (
    WorldModelV3,
    WorldModelV3Collision,
    WorldModelV3Event,
    WorldModelV3LocalEvent,
    event_targets,
    movement_targets,
    world_model_v3_collision_loss,
    world_model_v3_loss,
    local_obstacle_features,
)


def test_movement_targets_convert_displacements_to_classes():
    states = torch.tensor([[0 / 7, 3 / 7, 7 / 7, 0 / 7]])
    next_states = torch.tensor([[1 / 7, 3 / 7, 7 / 7, 0 / 7]])

    assert movement_targets(states, next_states).tolist() == [4]


def test_v3_heads_and_prediction_preserve_static_state_features():
    model = WorldModelV3()
    states = torch.zeros(2, 68)
    states[:, 2] = 1.0
    states[:, 4:] = 0.25
    actions = torch.tensor([0, 3])

    movement_logits, rewards, done_logits = model(states, actions)
    next_states, _, _ = model.predict(states, actions)

    assert movement_logits.shape == (2, 5)
    assert rewards.shape == (2,)
    assert done_logits.shape == (2,)
    assert torch.equal(next_states[:, 2:], states[:, 2:])


def test_v3_loss_accepts_replay_buffer_shapes():
    model = WorldModelV3()
    states = torch.zeros(4, 68)
    next_states = states.clone()
    next_states[:, 0] = 1 / 7
    actions = torch.zeros(4, dtype=torch.long)
    rewards = torch.full((4,), -0.05)
    terminated = torch.zeros(4)

    loss, metrics = world_model_v3_loss(
        model, states, actions, next_states, rewards, terminated
    )

    assert torch.isfinite(loss)
    assert set(metrics) == {"total_loss", "position_loss", "reward_loss", "done_loss"}


def test_event_metrics_distinguish_obstacles_boundaries_movement_and_goal():
    states = torch.zeros(4, 68)
    states[:, 2] = 1.0
    states[:, 3] = 1.0
    states[0, :2] = torch.tensor([1 / 7, 1 / 7])
    states[1, :2] = torch.tensor([0.0, 0.0])
    states[2, :2] = torch.tensor([1 / 7, 1 / 7])
    states[3, :2] = torch.tensor([6 / 7, 1 / 7])
    states[3, 2:4] = torch.tensor([1.0, 1 / 7])
    states[0, 4 + 1 * 8 + 2] = 1.0

    next_states = states.clone()
    next_states[2, 0] = 2 / 7
    next_states[3, :2] = torch.tensor([1.0, 1 / 7])
    actions = torch.tensor([3, 0, 3, 3])

    assert classify_events(states, next_states, actions).tolist() == [1, 0, 2, 3]


def test_collision_model_has_collision_head_and_compatible_prediction():
    model = WorldModelV3Collision()
    states = torch.zeros(2, 68)
    actions = torch.tensor([0, 1])
    next_states, rewards, collision, done = model.predict_with_collision(states, actions)

    assert next_states.shape == states.shape
    assert rewards.shape == (2,)
    assert collision.shape == (2,)
    assert done.shape == (2,)


def test_collision_model_loss_is_finite():
    model = WorldModelV3Collision()
    states = torch.zeros(4, 68)
    next_states = states.clone()
    next_states[:, 0] = 1 / 7
    actions = torch.zeros(4, dtype=torch.long)
    rewards = torch.tensor([-1.0, -0.05, 10.0, -1.0])
    terminated = torch.tensor([0.0, 0.0, 1.0, 0.0])

    loss, metrics = world_model_v3_collision_loss(
        model, states, actions, next_states, rewards, terminated
    )

    assert torch.isfinite(loss)
    assert "collision_loss" in metrics


def test_event_targets_separate_obstacles_and_boundaries():
    states = torch.zeros(4, 68)
    states[:, 2:4] = torch.tensor([1.0, 1.0])
    states[0, :2] = torch.tensor([1 / 7, 1 / 7])
    states[1, :2] = torch.tensor([0.0, 0.0])
    states[2, :2] = torch.tensor([1 / 7, 1 / 7])
    states[3, :2] = torch.tensor([6 / 7, 1 / 7])
    states[0, 4 + 1 * 8 + 2] = 1.0
    states[3, 2:4] = torch.tensor([1.0, 1 / 7])

    next_states = states.clone()
    next_states[2, 0] = 2 / 7
    next_states[3, :2] = torch.tensor([1.0, 1 / 7])
    actions = torch.tensor([3, 0, 3, 3])

    assert event_targets(states, next_states, actions).tolist() == [1, 0, 2, 3]


def test_event_model_exposes_compatible_collision_prediction():
    model = WorldModelV3Event()
    states = torch.zeros(2, 68)
    actions = torch.tensor([0, 1])
    next_states, rewards, collision, done = model.predict_with_collision(states, actions)

    assert next_states.shape == states.shape
    assert rewards.shape == collision.shape == done.shape == (2,)


def test_local_representation_has_nine_features_and_marks_boundaries():
    states = torch.zeros(1, 68)
    states[0, :2] = 0.0
    local = local_obstacle_features(states)

    assert local.shape == (1, 9)
    assert torch.equal(local[0, :3], torch.ones(3))


def test_local_event_model_preserves_public_prediction_interface():
    model = WorldModelV3LocalEvent()
    states = torch.zeros(2, 68)
    actions = torch.tensor([0, 1])
    next_states, rewards, collision, done = model.predict_with_collision(states, actions)

    assert next_states.shape == states.shape
    assert rewards.shape == collision.shape == done.shape == (2,)
