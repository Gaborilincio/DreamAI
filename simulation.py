"""Simulación visual y registro de EXP003."""

import csv
import argparse
import time
from collections import deque
from pathlib import Path

import pygame
import torch

from environment import Environment
from planner import Planner, load_world_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "world_model_v2.pt"
LOG_PATH = BASE_DIR / "experiments" / "EXP003_planning_optimization" / "episodes.csv"

GRID_SIZE = 8
CELL_SIZE = 72
GRID_X = 30
GRID_Y = 90
WIDTH = 1320
HEIGHT = 780
FPS = 60
STEP_INTERVAL = 300

BACKGROUND = (15, 23, 42)
PANEL = (30, 41, 59)
CELL = (38, 50, 70)
OBSTACLE = (100, 116, 139)
AGENT = (59, 130, 246)
GOAL = (34, 197, 94)
BEST_PATH = (74, 222, 128)
REAL_PATH = (56, 189, 248)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
WARNING = (251, 191, 36)

ACTION_NAMES = {0: "Arriba", 1: "Abajo", 2: "Izquierda", 3: "Derecha"}
CSV_FIELDS = [
    "episode_id", "map_id", "success", "steps", "total_reward", "collisions",
    "repeated_visits", "planning_loops", "prediction_accuracy",
    "average_planning_latency_ms", "horizon", "num_samples", "reward_clipping",
    "visit_penalty", "imagined_loop_penalty", "warm_start", "goal_consistency",
]


class Simulation:
    def __init__(self, model_version="v2"):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("DreamAI - Planner Optimization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.title_font = pygame.font.SysFont("consolas", 28, bold=True)

        self.model_version = model_version
        model_path = BASE_DIR / "models" / f"world_model_{model_version}.pt"
        self.model = load_world_model(
            model_path, device=torch.device("cpu"), version=model_version
        )
        self.planner = Planner(
            self.model,
            horizon=10,
            num_samples=1024,
            reward_clipping=True,
            visit_penalty=0.3,
            imagined_loop_penalty=0.1,
            warm_start=True,
            goal_consistency=True,
        )
        self.env = Environment(random_map=True, seed=2026)
        self.running = True
        self.paused = False
        self.show_futures = True
        self.show_heatmap = False
        self.step_interval = STEP_INTERVAL
        self.last_step = 0
        self.episode = 0
        self.map_id = 0
        self.completed_episodes = 0
        self.successes = 0
        self.reset_episode()

    def reset_episode(self, new_map=False, aborted=False):
        if aborted and self.steps:
            self.write_episode("aborted")
        if new_map:
            self.env.generate_map()
            self.map_id += 1

        self.episode += 1
        self.state = self.env.reset()
        self.planner.reset_memory()
        self.planner.reset_warm_start()
        self.planner.register_position(self.state)
        self.real_trajectory = [self.env.agent]
        self.recent_positions = deque(self.real_trajectory, maxlen=12)
        self.total_reward = 0.0
        self.steps = 0
        self.collisions = 0
        self.repeated_visits = 0
        self.planning_loops = 0
        self.correct_predictions = 0
        self.total_predictions = 0
        self.latencies = []
        self.plan_result = None
        self.done = False
        self.last_reward = 0.0
        self.episode_logged = False

    def detect_loop(self):
        positions = list(self.recent_positions)
        if len(positions) < 4:
            return False
        if positions[-1] == positions[-2] == positions[-3]:
            return True
        if len(positions) >= 4 and positions[-1] == positions[-3] and positions[-2] == positions[-4]:
            return True
        return len(set(positions[-4:])) <= 2

    def update(self):
        if self.done:
            return

        started = time.perf_counter()
        self.plan_result = self.planner.plan(self.state)
        self.latencies.append((time.perf_counter() - started) * 1000)
        action = self.plan_result["action"]

        predicted = self.plan_result["best_trajectory"]
        predicted_position = tuple((predicted[1] * (GRID_SIZE - 1)).round().astype(int))
        self.state, reward, terminated, truncated, info = self.env.step(action)
        self.planner.advance_warm_start(action)
        self.planner.register_position(self.state)

        self.total_reward += reward
        self.last_reward = reward
        self.steps += 1
        self.total_predictions += 1
        self.correct_predictions += predicted_position == self.env.agent
        self.collisions += int(info["collision"])
        self.real_trajectory.append(self.env.agent)
        self.recent_positions.append(self.env.agent)
        self.repeated_visits += int(
            self.planner.get_visit_count(self.env.agent) > 1
        )
        self.planning_loops += int(self.detect_loop())
        self.done = terminated or truncated

        if self.done:
            self.completed_episodes += 1
            self.successes += int(terminated)
            self.write_episode(bool(terminated))

    def write_episode(self, success):
        if self.episode_logged:
            return

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_file = not LOG_PATH.exists()
        row = {
            "episode_id": self.episode,
            "map_id": self.map_id,
            "success": success,
            "steps": self.steps,
            "total_reward": round(self.total_reward, 4),
            "collisions": self.collisions,
            "repeated_visits": self.repeated_visits,
            "planning_loops": self.planning_loops,
            "prediction_accuracy": round(self.correct_predictions / max(self.total_predictions, 1), 4),
            "average_planning_latency_ms": round(sum(self.latencies) / max(len(self.latencies), 1), 4),
            "horizon": self.planner.horizon,
            "num_samples": self.planner.num_samples,
            "reward_clipping": self.planner.reward_clipping,
            "visit_penalty": self.planner.visit_penalty if self.planner.use_visit_penalty else 0.0,
            "imagined_loop_penalty": self.planner.imagined_loop_penalty if self.planner.use_imagined_loop_penalty else 0.0,
            "warm_start": self.planner.warm_start,
            "goal_consistency": self.planner.goal_consistency,
        }
        with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self.episode_logged = True

    def draw_text(self, text, position, color=TEXT, font=None):
        self.screen.blit((font or self.font).render(str(text), True, color), position)

    def center(self, position):
        x, y = position
        return GRID_X + x * CELL_SIZE + CELL_SIZE // 2, GRID_Y + y * CELL_SIZE + CELL_SIZE // 2

    def draw(self):
        self.screen.fill(BACKGROUND)
        self.draw_text("DreamAI", (30, 15), font=self.title_font)
        self.draw_text(
            f"{self.model_version.upper()} | Planner Optimization", (30, 53), MUTED
        )

        visits = self.planner.position_memory
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                color = OBSTACLE if (x, y) in self.env.obstacles else CELL
                if self.show_heatmap and visits[(x, y)]:
                    intensity = min(180, 45 * visits[(x, y)])
                    color = (min(255, 120 + intensity), 70, 45)
                pygame.draw.rect(self.screen, color, (GRID_X + x * CELL_SIZE, GRID_Y + y * CELL_SIZE, CELL_SIZE - 3, CELL_SIZE - 3), border_radius=5)

        if self.show_futures and self.plan_result is not None:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            for trajectory, length in zip(self.plan_result["all_trajectories"][:60], self.plan_result["lengths"][:60]):
                points = [self.center(tuple((p * 7).round().astype(int))) for p in trajectory[:length + 1]]
                if len(points) > 1:
                    pygame.draw.lines(overlay, (*MUTED, 35), False, points, 2)
            points = [self.center(tuple((p * 7).round().astype(int))) for p in self.plan_result["best_trajectory"]]
            if len(points) > 1:
                pygame.draw.lines(overlay, (*BEST_PATH, 220), False, points, 4)
            self.screen.blit(overlay, (0, 0))

        if len(self.real_trajectory) > 1:
            pygame.draw.lines(self.screen, REAL_PATH, False, [self.center(p) for p in self.real_trajectory], 3)
        pygame.draw.circle(self.screen, GOAL, self.center(self.env.goal), 22)
        pygame.draw.circle(self.screen, AGENT, self.center(self.env.agent), 22)

        self.draw_panel()
        pygame.display.flip()

    def draw_panel(self):
        x, y = 650, 90
        pygame.draw.rect(self.screen, PANEL, (x, y, 640, 620), border_radius=10)
        self.draw_text("MONITOR DEL PLANIFICADOR", (x + 20, y + 18), MUTED)
        result = self.plan_result or {}
        loop = self.planning_loops > 0
        rows = [
            ("Estado", "PAUSADO" if self.paused else "FINALIZADO" if self.done else "EJECUTANDO"),
            ("Episodio / mapa", f"{self.episode} / {self.map_id}"),
            ("Pasos", self.steps),
            ("Horizonte / muestras", f"{self.planner.horizon} / {self.planner.num_samples}"),
            ("Acción", ACTION_NAMES.get(result.get("action"), "Sin acción")),
            ("Retorno neuronal", f"{result.get('raw_score', 0):.3f}"),
            ("Puntuación ajustada", f"{result.get('adjusted_score', 0):.3f}"),
            ("Recompensa real", f"{self.total_reward:.2f}"),
            ("Visitas repetidas / bucles", f"{self.repeated_visits} / {self.planning_loops}"),
            ("Exactitud predictiva", f"{self.correct_predictions / max(self.total_predictions, 1):.1%}"),
            ("Latencia media", f"{sum(self.latencies) / max(len(self.latencies), 1):.2f} ms"),
            ("Optimizaciones", f"C:{self.planner.reward_clipping} V:{self.planner.use_visit_penalty} B:{self.planner.use_imagined_loop_penalty}"),
            ("Warm / Goal", f"{self.planner.warm_start} / {self.planner.goal_consistency}"),
        ]
        for index, (label, value) in enumerate(rows):
            self.draw_text(label, (x + 20, y + 55 + index * 34), MUTED)
            self.draw_text(value, (x + 300, y + 55 + index * 34), WARNING if loop else TEXT)
        if loop:
            self.draw_text("ADVERTENCIA: posible bucle reciente", (x + 20, y + 565), WARNING)
        self.draw_text("ESPACIO pausa | R reinicia | N mapa | F futuros | H heatmap", (30, 680), MUTED)
        self.draw_text("C clipping | V visitas | B ciclos | W warm | G consistencia | ESC salir", (30, 710), MUTED)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.reset_episode(aborted=True)
                elif event.key == pygame.K_n:
                    self.reset_episode(new_map=True, aborted=True)
                elif event.key == pygame.K_f:
                    self.show_futures = not self.show_futures
                elif event.key == pygame.K_h:
                    self.show_heatmap = not self.show_heatmap
                elif event.key == pygame.K_c:
                    self.planner.reward_clipping = not self.planner.reward_clipping
                elif event.key == pygame.K_v:
                    self.planner.use_visit_penalty = not self.planner.use_visit_penalty
                elif event.key == pygame.K_b:
                    self.planner.use_imagined_loop_penalty = not self.planner.use_imagined_loop_penalty
                elif event.key == pygame.K_w:
                    self.planner.warm_start = not self.planner.warm_start
                    if not self.planner.warm_start:
                        self.planner.reset_warm_start()
                elif event.key == pygame.K_g:
                    self.planner.goal_consistency = not self.planner.goal_consistency
                elif event.key == pygame.K_UP:
                    self.planner.horizon = min(30, self.planner.horizon + 1)
                elif event.key == pygame.K_DOWN:
                    self.planner.horizon = max(1, self.planner.horizon - 1)
                elif event.key == pygame.K_RIGHT:
                    self.planner.num_samples = min(4096, self.planner.num_samples * 2)
                elif event.key == pygame.K_LEFT:
                    self.planner.num_samples = max(32, self.planner.num_samples // 2)
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.step_interval = max(50, self.step_interval - 50)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.step_interval = min(2000, self.step_interval + 50)

    def run(self):
        try:
            while self.running:
                self.handle_events()
                now = time.monotonic() * 1000
                if not self.paused and not self.done and now - self.last_step >= self.step_interval:
                    self.update()
                    self.last_step = now
                if self.done and now - self.last_step >= 2000:
                    self.reset_episode(new_map=True)
                    self.last_step = now
                self.draw()
                self.clock.tick(FPS)
        finally:
            if self.steps and not self.episode_logged:
                self.write_episode("aborted")
            pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("v2", "v3", "v3_collision", "v3_event", "v3_local_event"),
        default="v2",
    )
    Simulation(parser.parse_args().model).run()
