import torch

from planner import Planner


class DummyModel(torch.nn.Module):
    action_dim = 2

    def __init__(self, reward=100.0):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.reward = reward

    @torch.no_grad()
    def predict(self, states, actions):
        rewards = torch.full(
            (states.shape[0],), self.reward, device=states.device
        )
        done = torch.zeros(states.shape[0], device=states.device)
        return states.clone(), rewards, done


def test_position_memory_is_reset_between_episodes():
    planner = Planner(DummyModel(), num_samples=2, horizon=2)

    planner.register_position([0.0, 0.0, 1.0, 1.0])
    planner.register_position([0.0, 0.0, 1.0, 1.0])
    assert planner.get_visit_count((0, 0)) == 2

    planner.reset_memory()
    assert planner.get_visit_count((0, 0)) == 0


def test_reward_clipping_prevents_non_terminal_positive_rewards():
    planner = Planner(
        DummyModel(),
        horizon=2,
        num_samples=1,
        reward_clipping=True,
        goal_consistency=False,
    )

    result = planner.plan([0.0, 0.0, 1.0, 1.0])

    assert result["raw_score"] > 100
    assert result["adjusted_score"] < 0


def test_plan_returns_action_and_trajectory_data():
    planner = Planner(DummyModel(), horizon=2, num_samples=4)
    result = planner.plan([0.0, 0.0, 1.0, 1.0])

    assert result["action"] in (0, 1)
    assert result["best_trajectory"].shape[1] == 2
    assert "inconsistent_terminations" in result
