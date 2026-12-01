"""Evaluación headless del agente con un World Model entrenado."""

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from environment import Environment
from planner import Planner, load_world_model


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "experiments" / "EXP008_agent_evaluation"
GRID_SIZE = 8

CSV_FIELDS = [
    "episode_id",
    "map_id",
    "model_version",
    "success",
    "steps",
    "total_reward",
    "collisions",
    "repeated_visits",
    "planning_loops",
    "prediction_accuracy",
    "average_planning_latency_ms",
    "horizon",
    "num_samples",
    "seed",
    "goal",
    "start",
    "obstacles",
]


def model_path(version):
    filename = (
        "world_model_v3_collision.pt"
        if version == "v3_collision"
        else f"world_model_{version}.pt"
    )
    return BASE_DIR / "models" / filename


def loop_detected(history):
    positions = list(history)
    if len(positions) < 4:
        return False
    if positions[-1] == positions[-2] == positions[-3]:
        return True
    if positions[-1] == positions[-3] and positions[-2] == positions[-4]:
        return True
    return len(set(positions[-4:])) <= 2


def evaluate_episode(env, planner, episode_id, map_id, model_version, seed):
    state = env.reset()
    planner.reset_memory()
    planner.reset_warm_start()
    planner.register_position(state)

    history = deque([env.agent], maxlen=12)
    total_reward = 0.0
    collisions = 0
    repeated_visits = 0
    planning_loops = 0
    correct_predictions = 0
    latencies = []
    done = False
    steps = 0

    while not done:
        started = time.perf_counter()
        result = planner.plan(state)
        latencies.append((time.perf_counter() - started) * 1000)

        predicted = result["best_trajectory"]
        predicted_position = tuple(
            (predicted[1] * (GRID_SIZE - 1)).round().astype(int)
        )
        action = result["action"]

        state, reward, terminated, truncated, info = env.step(action)
        planner.advance_warm_start(action)
        planner.register_position(state)

        total_reward += reward
        collisions += int(info["collision"])
        correct_predictions += int(predicted_position == env.agent)
        repeated_visits += int(planner.get_visit_count(env.agent) > 1)
        history.append(env.agent)
        planning_loops += int(loop_detected(history))
        steps += 1
        done = terminated or truncated

    return {
        "episode_id": episode_id,
        "map_id": map_id,
        "model_version": model_version,
        "success": bool(terminated),
        "steps": steps,
        "total_reward": round(total_reward, 4),
        "collisions": collisions,
        "repeated_visits": repeated_visits,
        "planning_loops": planning_loops,
        "prediction_accuracy": round(correct_predictions / max(steps, 1), 4),
        "average_planning_latency_ms": round(
            sum(latencies) / max(len(latencies), 1), 4
        ),
        "horizon": planner.horizon,
        "num_samples": planner.num_samples,
        "seed": seed,
        "goal": json.dumps(env.goal),
        "start": json.dumps(env.start),
        "obstacles": json.dumps(sorted(env.obstacles)),
    }


def summarize(rows):
    completed = rows
    successes = [row for row in completed if row["success"]]

    def average(key):
        return sum(float(row[key]) for row in completed) / max(len(completed), 1)

    return {
        "episodes": len(completed),
        "successes": len(successes),
        "failures": len(completed) - len(successes),
        "success_rate": len(successes) / max(len(completed), 1),
        "averages": {
            "steps": average("steps"),
            "total_reward": average("total_reward"),
            "collisions": average("collisions"),
            "repeated_visits": average("repeated_visits"),
            "planning_loops": average("planning_loops"),
            "prediction_accuracy": average("prediction_accuracy"),
            "average_planning_latency_ms": average("average_planning_latency_ms"),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="v3_local_event")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de salida alternativo para una evaluación controlada.",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        raise ValueError("La cantidad de episodios debe ser positiva.")

    checkpoint = model_path(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(checkpoint, device=device, version=args.model)
    planner = Planner(
        model,
        horizon=10,
        num_samples=1024,
        reward_clipping=True,
        visit_penalty=0.3,
        imagined_loop_penalty=0.1,
        warm_start=True,
        goal_consistency=True,
        collision_penalty=1.0,
    )
    env = Environment(random_map=True, seed=args.seed)
    used_maps = set()
    rows = []

    for episode_id in range(1, args.episodes + 1):
        while True:
            env.generate_map()
            map_key = (frozenset(env.obstacles), env.goal)
            if map_key not in used_maps:
                used_maps.add(map_key)
                break

        row = evaluate_episode(
            env, planner, episode_id, episode_id, args.model, args.seed
        )
        rows.append(row)
        print(
            f"Episodio {episode_id:03d}/{args.episodes} | "
            f"Éxito: {row['success']} | "
            f"Pasos: {row['steps']} | "
            f"Recompensa: {row['total_reward']:.2f}"
        )

    output_dir = args.output_dir or OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    filename_suffix = "" if args.output_dir else f"_{args.model}"
    csv_path = output_dir / f"episodes{filename_suffix}.csv"
    json_path = output_dir / f"results{filename_suffix}.json"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model_version": args.model,
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "planner": {
            "horizon": planner.horizon,
            "num_samples": planner.num_samples,
            "gamma": planner.gamma,
            "reward_clipping": planner.reward_clipping,
            "visit_penalty": planner.visit_penalty,
            "imagined_loop_penalty": planner.imagined_loop_penalty,
            "warm_start": planner.warm_start,
            "goal_consistency": planner.goal_consistency,
            "collision_penalty": planner.collision_penalty,
        },
        "summary": summarize(rows),
        "episodes_csv": str(csv_path),
    }
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nResultados guardados en: {json_path}")
    print(f"Episodios guardados en: {csv_path}")


if __name__ == "__main__":
    main()
