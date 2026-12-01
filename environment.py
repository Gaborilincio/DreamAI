import random

import numpy as np


class Environment:
    ACTIONS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}

    def __init__(
        self, size=8, max_steps=100, num_obstacles=8, random_map=False, seed=None
    ):
        if size != 8:
            raise ValueError("El World Model actual requiere un mapa de 8x8.")

        if not 0 <= num_obstacles <= 62:
            raise ValueError("Cantidad de obstáculos inválida.")

        self.size = size
        self.max_steps = max_steps
        self.num_obstacles = num_obstacles
        self.rng = random.Random(seed)

        self.obstacles = {
            (2, 1),
            (2, 2),
            (2, 3),
            (5, 3),
            (5, 4),
            (4, 5),
            (5, 5),
            (6, 5),
        }

        self.goal = (7, 0)
        self.start = (0, 7)

        if random_map:
            self.generate_map()

        self.reset()

    def get_valid_positions(self):
        return [
            (x, y)
            for x in range(self.size)
            for y in range(self.size)
            if (x, y) not in self.obstacles
        ]

    def is_connected(self):
        free_cells = set(self.get_valid_positions())

        visited = {self.goal}
        pending = [self.goal]

        while pending:
            x, y = pending.pop()

            for dx, dy in self.ACTIONS.values():
                neighbor = (x + dx, y + dy)

                if neighbor in free_cells and neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)

        return visited == free_cells

    def generate_map(self):
        """Genera un mapa aleatorio y transitable."""

        cells = [(x, y) for x in range(self.size) for y in range(self.size)]

        for _ in range(1000):
            self.obstacles = set(self.rng.sample(cells, self.num_obstacles))

            free_cells = self.get_valid_positions()

            self.goal, self.start = self.rng.sample(free_cells, 2)

            if self.is_connected():
                return self.reset()

        raise RuntimeError("No se pudo generar un mapa conectado.")

    def reset(self, random_start=False):
        if random_start:
            positions = [p for p in self.get_valid_positions() if p != self.goal]

            self.agent = self.rng.choice(positions)

        else:
            self.agent = self.start

        self.steps = 0
        self.done = False

        return self.get_state()

    def get_state(self):
        positions = np.array(
            [self.agent[0], self.agent[1], self.goal[0], self.goal[1]], dtype=np.float32
        ) / (self.size - 1)

        obstacle_map = np.zeros((self.size, self.size), dtype=np.float32)

        for x, y in self.obstacles:
            obstacle_map[y, x] = 1

        return np.concatenate([positions, obstacle_map.flatten()])

    def step(self, action):
        if self.done:
            raise RuntimeError("El episodio terminó. Ejecuta reset().")

        if action not in self.ACTIONS:
            raise ValueError("Acción inválida.")

        dx, dy = self.ACTIONS[action]

        x, y = self.agent
        next_position = (x + dx, y + dy)

        self.steps += 1

        reward = -0.05
        collision = False
        event = "movement"

        # Colisión con límites
        if not (
            0 <= next_position[0] < self.size and 0 <= next_position[1] < self.size
        ):
            reward = -1.0
            collision = True
            event = "boundary"

        # Colisión con obstáculos
        elif next_position in self.obstacles:
            reward = -1.0
            collision = True
            event = "obstacle"

        else:
            self.agent = next_position

        terminated = self.agent == self.goal

        if terminated:
            reward = 10.0
            event = "goal"

        truncated = self.steps >= self.max_steps and not terminated

        self.done = terminated or truncated

        return (
            self.get_state(),
            reward,
            terminated,
            truncated,
            {"collision": collision, "event": event},
        )


if __name__ == "__main__":
    env = Environment(random_map=True, seed=42)

    print("Obstáculos:", env.obstacles)
    print("Objetivo:", env.goal)
    print("Agente:", env.agent)
    print("Mapa conectado:", env.is_connected())
    print("Dimensión del estado:", env.get_state().shape)

    print("\nRepresentación del mapa:\n")

    for y in range(env.size):
        row = []

        for x in range(env.size):
            position = (x, y)

            if position == env.agent:
                row.append("A")

            elif position == env.goal:
                row.append("G")

            elif position in env.obstacles:
                row.append("#")

            else:
                row.append(".")

        print(" ".join(row))
