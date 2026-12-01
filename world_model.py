"""Modelo del mundo para predecir transiciones del entorno."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WorldModel(nn.Module):
    def __init__(self, state_dim=68, action_dim=4, hidden_dim=128):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Capas ocultas compartidas
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Cabezal de posición futura
        self.position_head = nn.Sequential(nn.Linear(hidden_dim, 2), nn.Sigmoid())

        # Cabezal de recompensa
        self.reward_head = nn.Linear(hidden_dim, 1)

        # Cabezal de terminación
        self.done_head = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions):
        """
        Predice las consecuencias de una acción.

        states:  (batch_size, 68)
        actions: (batch_size,)
        """

        actions_one_hot = F.one_hot(actions.long(), num_classes=self.action_dim).float()

        # Combinar estado y acción
        inputs = torch.cat([states, actions_one_hot], dim=-1)

        features = self.network(inputs)

        # Realizar las tres predicciones
        next_position = self.position_head(features)

        reward = self.reward_head(features).squeeze(-1)

        done_logit = self.done_head(features).squeeze(-1)

        return next_position, reward, done_logit

    @torch.no_grad()
    def predict(self, states, actions):
        """
        Predice el siguiente estado completo.
        Utilizado durante la planificación.
        """

        next_position, reward, done_logit = self.forward(states, actions)

        # Conservar el objetivo y los obstáculos
        next_states = states.clone()

        # Actualizar únicamente la posición del agente
        next_states[..., :2] = next_position

        done_probability = torch.sigmoid(done_logit)

        return next_states, reward, done_probability


def world_model_loss(
    model,
    states,
    actions,
    next_states,
    rewards,
    terminated,
    position_weight=10.0,
    reward_weight=1.0,
    done_weight=1.0,
):
    # Predicciones del modelo
    pred_position, pred_reward, pred_done = model(states, actions)

    # Valores reales
    target_position = next_states[..., :2]

    # Error de posición
    position_loss = F.mse_loss(pred_position, target_position)

    # Error de recompensa
    reward_loss = F.mse_loss(pred_reward, rewards)

    # Error de terminación
    done_loss = F.binary_cross_entropy_with_logits(pred_done, terminated)

    # Pérdida total ponderada
    total_loss = (
        position_weight * position_loss
        + reward_weight * reward_loss
        + done_weight * done_loss
    )

    return total_loss, {
        "total_loss": total_loss.item(),
        "position_loss": position_loss.item(),
        "reward_loss": reward_loss.item(),
        "done_loss": done_loss.item(),
    }


MOVEMENT_DELTAS = {
    0: (0, 0),
    1: (0, -1),
    2: (0, 1),
    3: (-1, 0),
    4: (1, 0),
}


def movement_targets(states, next_states, grid_size=8):
    """Convierte dos posiciones normalizadas en clases de desplazamiento."""
    current = torch.round(states[..., :2] * (grid_size - 1)).long()
    future = torch.round(next_states[..., :2] * (grid_size - 1)).long()
    delta = future - current
    targets = torch.full(delta.shape[:-1], -1, dtype=torch.long, device=states.device)

    for class_id, (dx, dy) in MOVEMENT_DELTAS.items():
        targets[(delta[..., 0] == dx) & (delta[..., 1] == dy)] = class_id

    return targets


class WorldModelV3(nn.Module):
    """World Model V3 con clasificación discreta del desplazamiento."""

    version = "v3"

    def __init__(self, state_dim=68, action_dim=4, hidden_dim=128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.position_head = nn.Linear(hidden_dim, 5)
        self.reward_head = nn.Linear(hidden_dim, 1)
        self.done_head = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions):
        actions_one_hot = F.one_hot(actions.long(), num_classes=self.action_dim).float()
        features = self.network(torch.cat([states, actions_one_hot], dim=-1))
        return (
            self.position_head(features),
            self.reward_head(features).squeeze(-1),
            self.done_head(features).squeeze(-1),
        )

    @torch.no_grad()
    def predict(self, states, actions):
        movement_logits, reward, done_logit = self.forward(states, actions)
        movement = movement_logits.argmax(dim=-1)
        deltas = torch.tensor(
            [MOVEMENT_DELTAS[index] for index in range(5)],
            device=states.device,
            dtype=torch.float32,
        )
        current = torch.round(states[..., :2] * 7)
        next_cells = current + deltas[movement]
        next_cells = torch.clamp(next_cells, 0, 7)
        next_states = states.clone()
        next_states[..., :2] = next_cells / 7
        return next_states, reward, torch.sigmoid(done_logit)


def world_model_v3_loss(
    model,
    states,
    actions,
    next_states,
    rewards,
    terminated,
    position_weight=1.0,
    reward_weight=1.0,
    done_weight=1.0,
):
    movement_logits, pred_reward, pred_done = model(states, actions)
    targets = movement_targets(states, next_states)
    if (targets < 0).any():
        raise ValueError("Se encontraron desplazamientos inválidos en las experiencias.")

    position_loss = F.cross_entropy(movement_logits, targets)
    reward_loss = F.mse_loss(pred_reward, rewards)
    done_loss = F.binary_cross_entropy_with_logits(pred_done, terminated)
    total_loss = (
        position_weight * position_loss
        + reward_weight * reward_loss
        + done_weight * done_loss
    )
    return total_loss, {
        "total_loss": total_loss.item(),
        "position_loss": position_loss.item(),
        "reward_loss": reward_loss.item(),
        "done_loss": done_loss.item(),
    }


class WorldModelV3Collision(WorldModelV3):
    """V3 con un cabezal neuronal adicional para predecir colisiones."""

    version = "v3_collision"

    def __init__(self, state_dim=68, action_dim=4, hidden_dim=128):
        super().__init__(state_dim, action_dim, hidden_dim)
        self.collision_head = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions):
        actions_one_hot = F.one_hot(actions.long(), num_classes=self.action_dim).float()
        features = self.network(torch.cat([states, actions_one_hot], dim=-1))
        return (
            self.position_head(features),
            self.reward_head(features).squeeze(-1),
            self.collision_head(features).squeeze(-1),
            self.done_head(features).squeeze(-1),
        )

    @torch.no_grad()
    def predict_with_collision(self, states, actions):
        movement_logits, reward, collision_logit, done_logit = self.forward(
            states, actions
        )
        movement = movement_logits.argmax(dim=-1)
        deltas = torch.tensor(
            [MOVEMENT_DELTAS[index] for index in range(5)],
            device=states.device,
            dtype=torch.float32,
        )
        current = torch.round(states[..., :2] * 7)
        next_cells = torch.clamp(current + deltas[movement], 0, 7)
        next_states = states.clone()
        next_states[..., :2] = next_cells / 7
        return (
            next_states,
            reward,
            torch.sigmoid(collision_logit),
            torch.sigmoid(done_logit),
        )

    @torch.no_grad()
    def predict(self, states, actions):
        next_states, reward, _, done = self.predict_with_collision(states, actions)
        return next_states, reward, done


def world_model_v3_collision_loss(
    model,
    states,
    actions,
    next_states,
    rewards,
    terminated,
    position_weight=1.0,
    reward_weight=1.0,
    collision_weight=1.0,
    done_weight=1.0,
):
    movement_logits, pred_reward, pred_collision, pred_done = model(states, actions)
    targets = movement_targets(states, next_states)
    if (targets < 0).any():
        raise ValueError("Se encontraron desplazamientos inválidos en las experiencias.")

    collision_targets = (rewards <= -0.5).float()
    position_loss = F.cross_entropy(movement_logits, targets)
    reward_loss = F.mse_loss(pred_reward, rewards)
    collision_loss = F.binary_cross_entropy_with_logits(
        pred_collision, collision_targets
    )
    done_loss = F.binary_cross_entropy_with_logits(pred_done, terminated)
    total_loss = (
        position_weight * position_loss
        + reward_weight * reward_loss
        + collision_weight * collision_loss
        + done_weight * done_loss
    )
    return total_loss, {
        "total_loss": total_loss.item(),
        "position_loss": position_loss.item(),
        "reward_loss": reward_loss.item(),
        "collision_loss": collision_loss.item(),
        "done_loss": done_loss.item(),
    }


def event_targets(states, next_states, actions, grid_size=8):
    """Genera clases de evento sin ejecutar las reglas del entorno."""
    current = torch.round(states[..., :2] * (grid_size - 1)).long()
    future = torch.round(next_states[..., :2] * (grid_size - 1)).long()
    deltas = torch.tensor(
        [(0, -1), (0, 1), (-1, 0), (1, 0)],
        device=states.device,
    )
    attempted = current + deltas[actions.long()]
    boundary = ((attempted < 0) | (attempted >= grid_size)).any(dim=1)
    attempted = attempted.clamp(0, grid_size - 1)
    obstacle_map = states[..., 4:].reshape(-1, grid_size, grid_size)
    obstacle = ~boundary & obstacle_map[
        torch.arange(states.size(0), device=states.device),
        attempted[:, 1],
        attempted[:, 0],
    ].bool()
    goal = torch.round(states[..., 2:4] * (grid_size - 1)).long()
    reached_goal = (future == goal).all(dim=1)

    targets = torch.full(
        (states.size(0),), 2, dtype=torch.long, device=states.device
    )
    targets[boundary] = 0
    targets[obstacle] = 1
    targets[reached_goal] = 3
    return targets


class WorldModelV3Event(WorldModelV3):
    """V3 con clasificación explícita de movimiento, obstáculo, límite y meta."""

    version = "v3_event"

    def __init__(self, state_dim=68, action_dim=4, hidden_dim=128):
        super().__init__(state_dim, action_dim, hidden_dim)
        self.event_head = nn.Linear(hidden_dim, 4)

    def forward(self, states, actions):
        actions_one_hot = F.one_hot(actions.long(), num_classes=self.action_dim).float()
        features = self.network(torch.cat([states, actions_one_hot], dim=-1))
        return (
            self.position_head(features),
            self.reward_head(features).squeeze(-1),
            self.event_head(features),
            self.done_head(features).squeeze(-1),
        )

    @torch.no_grad()
    def predict_with_collision(self, states, actions):
        movement_logits, reward, event_logits, done_logit = self.forward(states, actions)
        movement = movement_logits.argmax(dim=-1)
        deltas = torch.tensor(
            [MOVEMENT_DELTAS[index] for index in range(5)],
            device=states.device,
            dtype=torch.float32,
        )
        current = torch.round(states[..., :2] * 7)
        next_cells = torch.clamp(current + deltas[movement], 0, 7)
        next_states = states.clone()
        next_states[..., :2] = next_cells / 7
        event_probabilities = torch.softmax(event_logits, dim=-1)
        collision_probability = event_probabilities[:, 1] + event_probabilities[:, 2]
        return (
            next_states,
            reward,
            collision_probability,
            torch.sigmoid(done_logit),
        )


def local_obstacle_features(states, grid_size=8):
    """Extrae una ventana 3x3 de obstáculos centrada en el agente."""
    obstacle_map = states[..., 4:].reshape(-1, grid_size, grid_size)
    agent = torch.round(states[..., :2] * (grid_size - 1)).long()
    features = []

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x = agent[:, 0] + dx
            y = agent[:, 1] + dy
            inside = (x >= 0) & (x < grid_size) & (y >= 0) & (y < grid_size)
            values = torch.ones(states.size(0), device=states.device)
            valid = inside.nonzero(as_tuple=True)[0]
            values[valid] = obstacle_map[valid, y[valid], x[valid]]
            features.append(values)

    return torch.stack(features, dim=-1)


class WorldModelV3LocalEvent(WorldModelV3Event):
    """V3 Event con una representación local 3x3 del mapa."""

    version = "v3_local_event"

    def __init__(self, state_dim=68, action_dim=4, hidden_dim=128):
        super().__init__(state_dim + 9, action_dim, hidden_dim)
        self.base_state_dim = state_dim

    def _prepare_states(self, states):
        if states.shape[-1] == self.base_state_dim + 9:
            return states
        if states.shape[-1] != self.base_state_dim:
            raise ValueError("Dimensión de estado incompatible con V3 Local Event.")
        return torch.cat([states, local_obstacle_features(states)], dim=-1)

    def forward(self, states, actions):
        states = self._prepare_states(states)
        return super().forward(states, actions)


def world_model_v3_event_loss(
    model,
    states,
    actions,
    next_states,
    rewards,
    terminated,
    position_weight=1.0,
    reward_weight=1.0,
    event_weight=1.0,
    done_weight=1.0,
):
    movement_logits, pred_reward, pred_event, pred_done = model(states, actions)
    movement = movement_targets(states, next_states)
    events = event_targets(states, next_states, actions)
    if (movement < 0).any():
        raise ValueError("Se encontraron desplazamientos inválidos en las experiencias.")

    position_loss = F.cross_entropy(movement_logits, movement)
    reward_loss = F.mse_loss(pred_reward, rewards)
    event_loss = F.cross_entropy(pred_event, events)
    done_loss = F.binary_cross_entropy_with_logits(pred_done, terminated)
    total_loss = (
        position_weight * position_loss
        + reward_weight * reward_loss
        + event_weight * event_loss
        + done_weight * done_loss
    )
    return total_loss, {
        "total_loss": total_loss.item(),
        "position_loss": position_loss.item(),
        "reward_loss": reward_loss.item(),
        "event_loss": event_loss.item(),
        "done_loss": done_loss.item(),
    }


if __name__ == "__main__":
    from environment import Environment

    env = Environment()

    model = WorldModel()

    state = env.reset()

    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

    action_tensor = torch.tensor([3])

    print("Arquitectura del modelo:")
    print(model)

    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nParámetros entrenables:", parameters)
    model.eval()

    next_state, reward, done = model.predict(state_tensor, action_tensor)

    print("\nEstado actual:", state_tensor.shape)
    print("Estado predicho:", next_state.shape)

    print("\nPosición actual:", state_tensor[0, :2])
    print("Posición predicha:", next_state[0, :2])

    print("Recompensa predicha:", reward.item())
    print("Probabilidad de terminar:", done.item())
