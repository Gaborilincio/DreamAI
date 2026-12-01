"""Diagnóstico independiente del World Model V3 Event."""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from environment import Environment
from world_model import MOVEMENT_DELTAS, WorldModelV3Event


SEED = 2027
NUM_MAPS = 100
GRID_SIZE = 8
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "world_model_v3_event.pt"
OUTPUT_DIR = BASE_DIR / "experiments" / "EXP006_model_diagnostics"

EVENT_NAMES = ["boundary", "obstacle", "movement", "goal"]


def movement_class(current, future):
    delta = (future[0] - current[0], future[1] - current[1])
    for class_id, expected in MOVEMENT_DELTAS.items():
        if delta == expected:
            return class_id
    return -1


def event_class(event):
    return {
        "boundary": 0,
        "obstacle": 1,
        "movement": 2,
        "goal": 3,
    }[event]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No existe el checkpoint: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WorldModelV3Event().to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    return model, device


def generate_map(env, used_maps):
    """Genera un mapa independiente y evita duplicados dentro de EXP006."""
    while True:
        env.generate_map()
        map_key = (frozenset(env.obstacles), env.goal)
        if map_key not in used_maps:
            used_maps.add(map_key)
            return


def collect_map_transitions(env):
    """Obtiene las etiquetas reales ejecutando cada transición del mapa."""
    transitions = []

    for position in env.get_valid_positions():
        if position == env.goal:
            continue

        for action in env.ACTIONS:
            env.reset()
            env.agent = position
            state = env.get_state()
            next_state, reward, terminated, truncated, info = env.step(action)
            transitions.append(
                {
                    "state": state,
                    "next_state": next_state,
                    "action": action,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "event": event_class(info["event"]),
                }
            )

    return transitions


def predict_batch(model, device, transitions):
    states = torch.tensor(
        np.stack([item["state"] for item in transitions]),
        dtype=torch.float32,
        device=device,
    )
    actions = torch.tensor(
        [item["action"] for item in transitions],
        dtype=torch.long,
        device=device,
    )

    with torch.inference_mode():
        movement_logits, rewards, event_logits, done_logits = model(states, actions)

    return {
        "states": states.cpu().numpy(),
        "actions": actions.cpu().numpy(),
        "movement": movement_logits.argmax(dim=-1).cpu().numpy(),
        "reward": rewards.cpu().numpy(),
        "event": event_logits.argmax(dim=-1).cpu().numpy(),
        "done": torch.sigmoid(done_logits).cpu().numpy(),
    }


def update_metrics(metrics, transitions, predictions):
    for index, transition in enumerate(transitions):
        state = transition["state"]
        next_state = transition["next_state"]
        current = tuple(np.rint(state[:2] * 7).astype(int))
        future = tuple(np.rint(next_state[:2] * 7).astype(int))
        actual_movement = movement_class(current, future)
        actual_event = transition["event"]
        predicted_movement = int(predictions["movement"][index])
        predicted_event = int(predictions["event"][index])
        predicted_reward = float(predictions["reward"][index])
        predicted_done = float(predictions["done"][index]) >= 0.5

        metrics["total"] += 1
        metrics["event_confusion"][actual_event, predicted_event] += 1
        metrics["movement_confusion"][actual_movement, predicted_movement] += 1
        metrics["movement_correct_by_event"][actual_event] += int(
            predicted_movement == actual_movement
        )
        metrics["event_totals"][actual_event] += 1

        if actual_event == 2:
            metrics["free_movement_total"] += 1
            metrics["action_incompatible"] += int(
                predicted_movement != transition["action"] + 1
            )

        if predicted_event in (0, 1):
            metrics["predicted_collision_total"] += 1
            metrics["predicted_collision_with_movement"] += int(
                predicted_movement != 0
            )

        predicted_cells = np.array(current) + np.array(
            MOVEMENT_DELTAS[predicted_movement]
        )
        inside = bool(np.all((predicted_cells >= 0) & (predicted_cells < GRID_SIZE)))
        occupied = False
        if inside:
            x, y = predicted_cells
            occupied = bool(state[4 + y * GRID_SIZE + x] > 0.5)

        if predicted_movement != 0:
            metrics["predicted_movement_total"] += 1
            metrics["movement_to_occupied"] += int(occupied)

        predicted_collision = predicted_event in (0, 1)
        actual_collision = actual_event in (0, 1)
        predicted_goal = predicted_event == 3
        actual_goal = actual_event == 3
        contradiction = (
            (predicted_collision and predicted_movement != 0)
            or (predicted_collision and predicted_reward > -0.5)
            or (not predicted_collision and predicted_reward <= -0.5)
            or (predicted_goal != predicted_done)
            or (predicted_goal and not actual_goal)
            or (actual_collision and predicted_movement != 0)
        )
        metrics["contradictions"] += int(contradiction)
        metrics["contradiction_parts"]["movement_event"] += int(
            (predicted_collision and predicted_movement != 0)
            or (actual_collision and predicted_movement != 0)
        )
        metrics["contradiction_parts"]["event_reward"] += int(
            (predicted_collision and predicted_reward > -0.5)
            or (not predicted_collision and predicted_reward <= -0.5)
        )
        metrics["contradiction_parts"]["event_done_goal"] += int(
            predicted_goal != predicted_done
        )
        metrics["contradiction_parts"]["predicted_goal_actual_event"] += int(
            predicted_goal and not actual_goal
        )


def classification_metrics(confusion):
    result = {}
    for class_id, name in enumerate(EVENT_NAMES):
        true_positive = confusion[class_id, class_id]
        precision = true_positive / max(confusion[:, class_id].sum(), 1)
        recall = true_positive / max(confusion[class_id, :].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        result[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[class_id, :].sum()),
        }
    return result


def save_confusion_matrix(matrix, labels, filename, title):
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar(label="Cantidad")
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title(title)
    for row in range(len(labels)):
        for column in range(len(labels)):
            plt.text(column, row, int(matrix[row, column]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def run_diagnostic():
    random.seed(SEED)
    np.random.seed(SEED)
    model, device = load_model()
    env = Environment(seed=SEED)
    used_maps = set()
    metrics = {
        "total": 0,
        "event_confusion": np.zeros((4, 4), dtype=np.int64),
        "movement_confusion": np.zeros((5, 5), dtype=np.int64),
        "movement_correct_by_event": np.zeros(4, dtype=np.int64),
        "event_totals": np.zeros(4, dtype=np.int64),
        "predicted_collision_total": 0,
        "predicted_collision_with_movement": 0,
        "predicted_movement_total": 0,
        "movement_to_occupied": 0,
        "free_movement_total": 0,
        "action_incompatible": 0,
        "contradictions": 0,
        "contradiction_parts": {
            "movement_event": 0,
            "event_reward": 0,
            "event_done_goal": 0,
            "predicted_goal_actual_event": 0,
        },
    }

    maps_evaluated = 0
    transitions_evaluated = 0
    for _ in range(NUM_MAPS):
        generate_map(env, used_maps)
        transitions = collect_map_transitions(env)
        predictions = predict_batch(model, device, transitions)
        update_metrics(metrics, transitions, predictions)
        maps_evaluated += 1
        transitions_evaluated += len(transitions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    event_confusion = metrics["event_confusion"]
    movement_confusion = metrics["movement_confusion"]
    event_accuracy = np.trace(event_confusion) / max(metrics["total"], 1)
    movement_by_event = {
        EVENT_NAMES[index]: {
            "accuracy": metrics["movement_correct_by_event"][index]
            / max(metrics["event_totals"][index], 1),
            "count": int(metrics["event_totals"][index]),
        }
        for index in range(4)
    }

    results = {
        "model": "v3_event",
        "checkpoint": str(MODEL_PATH),
        "seed": SEED,
        "maps_evaluated": maps_evaluated,
        "transitions_evaluated": transitions_evaluated,
        "event_accuracy": event_accuracy,
        "event_metrics": classification_metrics(event_confusion),
        "event_confusion_matrix": event_confusion.tolist(),
        "movement_confusion_matrix": movement_confusion.tolist(),
        "movement_accuracy_by_event": movement_by_event,
        "predicted_collision_with_movement_rate": metrics[
            "predicted_collision_with_movement"
        ] / max(metrics["predicted_collision_total"], 1),
        "movement_to_occupied_rate": metrics["movement_to_occupied"]
        / max(metrics["predicted_movement_total"], 1),
        "action_incompatible_rate": metrics["action_incompatible"]
        / max(metrics["free_movement_total"], 1),
        "contradiction_rate": metrics["contradictions"]
        / max(metrics["total"], 1),
        "contradiction_breakdown": metrics["contradiction_parts"],
        "definitions": {
            "predicted_collision_with_movement_rate": "Predicciones de obstáculo o límite cuyo desplazamiento predicho no es quieto.",
            "movement_to_occupied_rate": "Movimientos predichos que terminan sobre una casilla marcada como obstáculo.",
            "action_incompatible_rate": "Movimientos predichos incompatibles con la acción, calculado solo sobre transiciones reales de movimiento libre.",
            "contradiction_rate": "Porcentaje de muestras con al menos una contradicción entre movimiento, evento, recompensa o terminación.",
        },
    }

    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_confusion_matrix(
        event_confusion,
        EVENT_NAMES,
        "event_confusion_matrix.png",
        "Matriz de confusión de eventos",
    )
    save_confusion_matrix(
        movement_confusion,
        ["quieto", "arriba", "abajo", "izquierda", "derecha"],
        "movement_confusion_matrix.png",
        "Matriz de confusión de desplazamientos",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_diagnostic()
