"""Planificador MPC neuronal con random shooting."""

from collections import Counter

import torch

from world_model import (
    WorldModel,
    WorldModelV3,
    WorldModelV3Collision,
    WorldModelV3Event,
    WorldModelV3LocalEvent,
)


class Planner:
    def __init__(
        self,
        model,
        horizon=10,
        num_samples=1024,
        gamma=0.99,
        done_threshold=0.5,
        snap_to_grid=True,
        grid_size=8,
        reward_clipping=True,
        visit_penalty=0.3,
        imagined_loop_penalty=0.1,
        warm_start=True,
        goal_consistency=True,
        use_visit_penalty=True,
        use_imagined_loop_penalty=True,
        collision_penalty=1.0,
        use_collision_penalty=True,
    ):
        if horizon < 1 or num_samples < 1:
            raise ValueError("El horizonte y las muestras deben ser positivos.")

        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.horizon = horizon
        self.num_samples = num_samples
        self.gamma = gamma
        self.done_threshold = done_threshold
        self.snap_to_grid = snap_to_grid
        self.grid_size = grid_size
        self.reward_clipping = reward_clipping
        self.visit_penalty = visit_penalty
        self.imagined_loop_penalty = imagined_loop_penalty
        self.warm_start = warm_start
        self.goal_consistency = goal_consistency
        self.use_visit_penalty = use_visit_penalty
        self.use_imagined_loop_penalty = use_imagined_loop_penalty
        self.collision_penalty = collision_penalty
        self.use_collision_penalty = use_collision_penalty
        self.action_dim = model.action_dim
        self.position_memory = Counter()
        self.previous_sequence = None

    def _position(self, state):
        position = torch.as_tensor(state, device=self.device)[:2].float()
        if self.snap_to_grid:
            position = torch.round(position * (self.grid_size - 1)).long()
        return tuple(int(value) for value in position.cpu().tolist())

    def register_position(self, state):
        """Registra la posición real actual del agente."""
        position = self._position(state)
        self.position_memory[position] += 1
        return position

    def reset_memory(self):
        """Reinicia las visitas del episodio actual."""
        self.position_memory.clear()

    def get_visit_count(self, position):
        return self.position_memory[position]

    def reset_warm_start(self):
        self.previous_sequence = None

    def advance_warm_start(self, action):
        """Descarta la acción ejecutada y conserva el resto de la secuencia."""
        if not self.warm_start or self.previous_sequence is None:
            return

        sequence = self.previous_sequence
        if sequence.numel() <= 1:
            self.previous_sequence = None
        else:
            self.previous_sequence = sequence[1:].clone()

    def _visit_counts(self, positions):
        counts = torch.zeros(
            positions.shape[0], device=self.device, dtype=torch.float32
        )
        for position, count in self.position_memory.items():
            x, y = position
            valid = (
                (positions[:, 0] == x)
                & (positions[:, 1] == y)
            )
            counts += valid.float() * count
        return counts

    def generate_action_sequences(self):
        sequences = torch.randint(
            0,
            self.action_dim,
            (self.num_samples, self.horizon),
            device=self.device,
        )

        if self.warm_start and self.previous_sequence is not None:
            length = min(self.previous_sequence.numel(), self.horizon)
            sequences[0, :length] = self.previous_sequence[:length]

        return sequences

    @torch.no_grad()
    def imagine(self, state, action_sequences):
        state = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        action_sequences = action_sequences.to(self.device).long()
        num_samples, horizon = action_sequences.shape
        states = state.repeat(num_samples, 1)
        active = torch.ones(num_samples, dtype=torch.bool, device=self.device)
        raw_scores = torch.zeros(num_samples, device=self.device)
        scores = torch.zeros(num_samples, device=self.device)
        visit_costs = torch.zeros(num_samples, device=self.device)
        collision_costs = torch.zeros(num_samples, device=self.device)
        loop_counts = torch.zeros(num_samples, device=self.device)
        inconsistent = torch.zeros(num_samples, dtype=torch.long, device=self.device)
        predicted_goals = torch.zeros(num_samples, dtype=torch.bool, device=self.device)
        lengths = torch.full((num_samples,), horizon, dtype=torch.long, device=self.device)
        trajectories = [states[:, :2].clone()]
        history = [states[:, :2].clone()]
        discount = 1.0

        goal = torch.round(state[0, 2:4] * (self.grid_size - 1)).long()

        for step in range(horizon):
            if hasattr(self.model, "predict_with_collision"):
                (
                    next_states,
                    raw_rewards,
                    collision_probabilities,
                    done_probabilities,
                ) = self.model.predict_with_collision(
                    states, action_sequences[:, step]
                )
            else:
                next_states, raw_rewards, done_probabilities = self.model.predict(
                    states, action_sequences[:, step]
                )
                collision_probabilities = torch.zeros_like(raw_rewards)

            if self.snap_to_grid:
                scale = self.grid_size - 1
                next_states[:, :2] = torch.round(next_states[:, :2] * scale) / scale

            next_positions = torch.round(
                next_states[:, :2] * (self.grid_size - 1)
            ).long()
            goal_match = (next_positions == goal).all(dim=1)
            predicted_done = done_probabilities >= self.done_threshold
            finished = active & predicted_done

            if self.goal_consistency:
                inconsistent += (finished & ~goal_match).long()
                finished &= goal_match

            clipped_rewards = raw_rewards
            if self.reward_clipping:
                clipped_rewards = torch.clamp(clipped_rewards, -1.0, 10.0)
                clipped_rewards = torch.where(
                    finished,
                    clipped_rewards,
                    torch.minimum(clipped_rewards, torch.full_like(clipped_rewards, -0.05)),
                )

            repeated = torch.stack(
                [(previous == next_positions).all(dim=1) for previous in history], dim=1
            ).any(dim=1)
            loop_counts += (active & repeated).float()

            visit_cost = self._visit_counts(next_positions)
            visit_cost = torch.where(finished, torch.zeros_like(visit_cost), visit_cost)
            loop_cost = torch.where(
                finished, torch.zeros_like(loop_counts), loop_counts
            )
            penalty = torch.zeros_like(clipped_rewards)
            if self.use_visit_penalty:
                penalty += self.visit_penalty * visit_cost
            if self.use_imagined_loop_penalty:
                penalty += self.imagined_loop_penalty * loop_cost
            if self.use_collision_penalty:
                penalty += self.collision_penalty * collision_probabilities

            raw_scores += torch.where(active, discount * raw_rewards, torch.zeros_like(raw_rewards))
            scores += torch.where(
                active, discount * (clipped_rewards - penalty), torch.zeros_like(clipped_rewards)
            )
            visit_costs += torch.where(active, discount * visit_cost, torch.zeros_like(visit_cost))
            collision_costs += torch.where(
                active,
                discount * collision_probabilities,
                torch.zeros_like(collision_probabilities),
            )
            states = torch.where(active.unsqueeze(1), next_states, states)
            history.append(next_positions)
            trajectories.append(states[:, :2].clone())
            lengths[finished] = step + 1
            predicted_goals |= finished
            active &= ~finished
            discount *= self.gamma

            if not active.any():
                break

        return {
            "scores": scores,
            "raw_scores": raw_scores,
            "trajectories": torch.stack(trajectories, dim=1),
            "predicted_goals": predicted_goals,
            "lengths": lengths,
            "visit_costs": visit_costs,
            "collision_costs": collision_costs,
            "loop_counts": loop_counts,
            "inconsistent_terminations": inconsistent,
        }

    @torch.no_grad()
    def plan(self, state):
        action_sequences = self.generate_action_sequences()
        warm_start_used = bool(
            self.warm_start and self.previous_sequence is not None
        )
        imagined = self.imagine(state, action_sequences)
        best_index = torch.argmax(imagined["scores"]).item()
        best_sequence = action_sequences[best_index]
        best_length = imagined["lengths"][best_index].item()

        if self.warm_start:
            self.previous_sequence = best_sequence.clone()

        return {
            "action": int(best_sequence[0].item()),
            "score": imagined["scores"][best_index].item(),
            "adjusted_score": imagined["scores"][best_index].item(),
            "raw_score": imagined["raw_scores"][best_index].item(),
            "action_sequence": best_sequence[:best_length].cpu().numpy(),
            "best_trajectory": imagined["trajectories"][best_index, :best_length + 1].cpu().numpy(),
            "all_trajectories": imagined["trajectories"].cpu().numpy(),
            "all_scores": imagined["scores"].cpu().numpy(),
            "lengths": imagined["lengths"].cpu().numpy(),
            "predicted_goal": bool(imagined["predicted_goals"][best_index].item()),
            "num_predicted_goals": int(imagined["predicted_goals"].sum().item()),
            "visit_penalty": imagined["visit_costs"][best_index].item(),
            "collision_penalty": imagined["collision_costs"][best_index].item(),
            "imagined_loops": int(imagined["loop_counts"][best_index].item()),
            "inconsistent_terminations": int(
                imagined["inconsistent_terminations"][best_index].item()
            ),
            "warm_start_used": warm_start_used,
        }


def load_world_model(model_path, device=None, version="v2"):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_class = {
        "v2": WorldModel,
        "v3": WorldModelV3,
        "v3_collision": WorldModelV3Collision,
        "v3_event": WorldModelV3Event,
        "v3_local_event": WorldModelV3LocalEvent,
    }.get(version)
    if model_class is None:
        raise ValueError(f"Versión de World Model no soportada: {version}")
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model
