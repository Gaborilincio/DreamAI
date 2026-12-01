import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, terminated, truncated):
        """Almacena una experiencia del agente."""

        experience = (
            np.array(state, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            bool(terminated),
            bool(truncated),
        )

        self.buffer.append(experience)

    def sample(self, batch_size):
        """Obtiene un lote aleatorio de experiencias."""

        if batch_size <= 0:
            raise ValueError("El tamaño del batch debe ser positivo.")

        if batch_size > len(self.buffer):
            raise ValueError("No hay suficientes experiencias.")

        batch = random.sample(self.buffer, batch_size)

        (states, actions, rewards, next_states, terminated, truncated) = zip(*batch)

        return {
            "states": np.stack(states),
            "actions": np.array(actions, dtype=np.int64),
            "rewards": np.array(rewards, dtype=np.float32),
            "next_states": np.stack(next_states),
            "terminated": np.array(terminated, dtype=np.float32),
            "truncated": np.array(truncated, dtype=np.float32),
        }

    def clear(self):
        """Elimina todas las experiencias."""

        self.buffer.clear()

    def is_ready(self, batch_size):
        """Comprueba si hay suficientes experiencias."""

        return 0 < batch_size <= len(self.buffer)

    def __len__(self):
        """Devuelve la cantidad de experiencias."""

        return len(self.buffer)
