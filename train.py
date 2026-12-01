"""Entrenamiento reproducible de los World Models V2 y V3."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from environment import Environment
from replay_buffer import ReplayBuffer
from world_model import (
    WorldModel,
    WorldModelV3,
    WorldModelV3Collision,
    WorldModelV3Event,
    WorldModelV3LocalEvent,
    movement_targets,
    world_model_loss,
    world_model_v3_loss,
    world_model_v3_collision_loss,
    world_model_v3_event_loss,
    event_targets,
)

SEED = 42

NUM_MAPS = 500
TRAIN_MAPS = 400
EXPERIENCES_PER_MAP = 100

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "world_model_v2.pt"

EXPERIMENTS_DIR = BASE_DIR / "experiments" / "EXP002_random_environment"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def enumerate_transitions(env):
    transitions = {"movement": [], "obstacle": [], "boundary": [], "goal": []}

    for position in env.get_valid_positions():
        if position == env.goal:
            continue

        for action in env.ACTIONS:
            env.reset()
            env.agent = position

            state = env.get_state()

            (next_state, reward, terminated, truncated, info) = env.step(action)

            experience = (state, action, reward, next_state, terminated, truncated)

            event = info["event"]

            transitions[event].append(experience)

    return transitions


def collect_experiences():
    train_buffer = ReplayBuffer(capacity=TRAIN_MAPS * EXPERIENCES_PER_MAP)

    val_buffer = ReplayBuffer(capacity=(NUM_MAPS - TRAIN_MAPS) * EXPERIENCES_PER_MAP)

    env = Environment(seed=SEED)

    used_maps = set()

    train_counts = Counter()
    val_counts = Counter()

    distribution = {"movement": 40, "obstacle": 20, "boundary": 20, "goal": 20}

    for map_id in tqdm(range(NUM_MAPS), desc="Generando entornos"):
        # Evitar repetir configuraciones
        while True:
            env.generate_map()

            map_key = frozenset(env.obstacles)

            if map_key not in used_maps:
                used_maps.add(map_key)
                break

        transitions = enumerate_transitions(env)

        # Entrenamiento balanceado
        if map_id < TRAIN_MAPS:
            for event, amount in distribution.items():
                selected = random.choices(transitions[event], k=amount)

                for experience in selected:
                    train_buffer.add(*experience)

                train_counts[event] += len(selected)

        # Validación sin balanceo artificial
        else:
            all_transitions = [
                (event, experience)
                for event, experiences in transitions.items()
                for experience in experiences
            ]

            selected = random.sample(all_transitions, EXPERIENCES_PER_MAP)

            for event, experience in selected:
                val_buffer.add(*experience)

                val_counts[event] += 1

    print("\nDistribución de entrenamiento:")

    for event, count in train_counts.items():
        print(f"{event:12}: {count}")

    print("\nDistribución de validación:")

    for event, count in val_counts.items():
        print(f"{event:12}: {count}")

    return train_buffer, val_buffer


def create_loader(buffer, shuffle=False):
    batch = buffer.sample(len(buffer))

    dataset = TensorDataset(
        torch.tensor(batch["states"], dtype=torch.float32),
        torch.tensor(batch["actions"], dtype=torch.long),
        torch.tensor(batch["next_states"], dtype=torch.float32),
        torch.tensor(batch["rewards"], dtype=torch.float32),
        torch.tensor(batch["terminated"], dtype=torch.float32),
    )

    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, loader, optimizer=None, loss_function=world_model_loss):
    training = optimizer is not None

    model.train(training)

    totals = {
        "total_loss": 0.0,
        "position_loss": 0.0,
        "reward_loss": 0.0,
        "done_loss": 0.0,
    }

    samples = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            (states, actions, next_states, rewards, terminated) = [
                tensor.to(DEVICE) for tensor in batch
            ]

            if training:
                optimizer.zero_grad()

            loss, metrics = loss_function(
                model, states, actions, next_states, rewards, terminated
            )

            if training:
                loss.backward()
                optimizer.step()

            batch_size = states.size(0)

            samples += batch_size

            for key in totals:
                totals[key] += metrics[key] * batch_size

            for key, value in metrics.items():
                if key not in totals:
                    totals[key] = value * batch_size

    return {key: value / samples for key, value in totals.items()}


@torch.no_grad()
def evaluate_predictions(model, loader):
    model.eval()

    total = 0
    correct_positions = 0
    reward_absolute_error = 0.0

    true_positive = 0
    false_positive = 0
    false_negative = 0

    for batch in loader:
        (states, actions, next_states, rewards, terminated) = [
            tensor.to(DEVICE) for tensor in batch
        ]

        predicted, pred_rewards, pred_done = model.predict(states, actions)

        # Convertir coordenadas normalizadas
        # a posiciones discretas del mapa
        pred_cells = torch.round(predicted[:, :2] * 7)

        real_cells = torch.round(next_states[:, :2] * 7)

        correct_positions += (pred_cells == real_cells).all(dim=1).sum().item()

        reward_absolute_error += torch.abs(pred_rewards - rewards).sum().item()

        predicted_done = pred_done >= 0.5
        real_done = terminated.bool()

        true_positive += (predicted_done & real_done).sum().item()

        false_positive += (predicted_done & ~real_done).sum().item()

        false_negative += (~predicted_done & real_done).sum().item()

        total += states.size(0)

    precision = true_positive / max(true_positive + false_positive, 1)

    recall = true_positive / max(true_positive + false_negative, 1)

    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "position_accuracy": correct_positions / total,
        "reward_mae": reward_absolute_error / total,
        "goal_precision": precision,
        "goal_recall": recall,
        "goal_f1": f1,
    }


def plot_history(history):
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "total_loss": "Pérdida total",
        "position_loss": "Error de posición",
        "reward_loss": "Error de recompensa",
        "done_loss": "Error de terminación",
        "collision_loss": "Error de colisión",
    }

    for key, title in metrics.items():
        if key not in history["train"]:
            continue
        plt.figure(figsize=(10, 5))
        plt.plot(history["train"][key], label="Entrenamiento")
        plt.plot(history["val"][key], label="Validación")
        plt.title(title)
        plt.xlabel("Época")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(EXPERIMENTS_DIR / f"{key}.png", dpi=150)
        plt.close()


@torch.no_grad()
def classify_events(states, next_states, actions):
    """Clasifica una transición sin usar el paso del entorno real."""
    current = torch.round(states[:, :2] * 7).long()
    future = torch.round(next_states[:, :2] * 7).long()
    action_deltas = torch.tensor(
        [(0, -1), (0, 1), (-1, 0), (1, 0)],
        device=states.device,
    )
    attempted = current + action_deltas[actions]
    boundary = ((attempted < 0) | (attempted > 7)).any(dim=1)
    attempted_cells = attempted.clamp(0, 7)
    obstacle_map = states[:, 4:].reshape(-1, 8, 8)
    obstacle = ~boundary & obstacle_map[
        torch.arange(states.size(0), device=states.device),
        attempted_cells[:, 1],
        attempted_cells[:, 0],
    ].bool()
    goal = torch.round(states[:, 2:4] * 7).long()
    reached_goal = (future == goal).all(dim=1)

    events = torch.full(
        (states.size(0),), -1, dtype=torch.long, device=states.device
    )
    events[boundary] = 0
    events[obstacle] = 1
    events[~(boundary | obstacle | reached_goal)] = 2
    events[reached_goal] = 3
    return events


@torch.no_grad()
def evaluate_v3(model, loader):
    model.eval()
    confusion = np.zeros((5, 5), dtype=np.int64)
    total = 0
    correct = 0
    valid_total = 0
    valid_correct = 0
    free_movement_total = 0
    out_of_map = 0
    action_incompatible = 0
    occupied_predictions = 0
    false_occupied_predictions = 0
    obstacle_collision_total = 0
    obstacle_collision_correct = 0
    boundary_collision_total = 0
    boundary_collision_correct = 0
    event_totals = {name: 0 for name in ("boundary", "obstacle", "movement", "goal")}
    event_correct = {name: 0 for name in event_totals}

    deltas = torch.tensor(
        [[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]],
        device=DEVICE,
    )

    for states, actions, next_states, _, _ in loader:
        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        next_states = next_states.to(DEVICE)
        logits, _, *_ = model(states, actions)
        predicted = logits.argmax(dim=-1)
        targets = movement_targets(states, next_states)
        events = classify_events(states, next_states, actions)

        for target, prediction in zip(targets.cpu().numpy(), predicted.cpu().numpy()):
            confusion[target, prediction] += 1

        total += targets.numel()
        correct += (predicted == targets).sum().item()
        valid = targets != 0
        valid_total += valid.sum().item()
        valid_correct += ((predicted == targets) & valid).sum().item()

        current = torch.round(states[:, :2] * 7).long()
        predicted_cells = current + deltas[predicted]
        out_of_map += ((predicted_cells < 0) | (predicted_cells > 7)).any(dim=1).sum().item()
        free_movement = events == 2
        free_movement_total += free_movement.sum().item()
        action_incompatible += (
            free_movement & (predicted != actions + 1)
        ).sum().item()

        action_deltas = deltas[actions + 1]
        attempted_cells = current + action_deltas
        boundary_collision = ((attempted_cells < 0) | (attempted_cells > 7)).any(dim=1)
        clipped_attempts = attempted_cells.clamp(0, 7)
        obstacle_map = states[:, 4:].reshape(-1, 8, 8)
        obstacle_collision = ~boundary_collision & obstacle_map[
            torch.arange(states.size(0), device=DEVICE),
            clipped_attempts[:, 1],
            clipped_attempts[:, 0],
        ].bool()
        obstacle_collision_total += (events == 1).sum().item()
        obstacle_collision_correct += ((predicted == 0) & (events == 1)).sum().item()
        boundary_collision_total += (events == 0).sum().item()
        boundary_collision_correct += ((predicted == 0) & (events == 0)).sum().item()

        for event_id, event_name in enumerate(event_totals):
            mask = events == event_id
            event_totals[event_name] += mask.sum().item()
            event_correct[event_name] += (predicted[mask] == targets[mask]).sum().item()

        safe_cells = predicted_cells.clamp(0, 7)
        predicted_occupied = obstacle_map[
            torch.arange(states.size(0), device=DEVICE),
            safe_cells[:, 1],
            safe_cells[:, 0],
        ].bool()
        occupied_predictions += predicted_occupied.sum().item()
        false_occupied_predictions += (predicted_occupied & (events != 1)).sum().item()

    precision = []
    recall = []
    f1 = []
    for class_id in range(5):
        true_positive = confusion[class_id, class_id]
        class_precision = true_positive / max(confusion[:, class_id].sum(), 1)
        class_recall = true_positive / max(confusion[class_id, :].sum(), 1)
        precision.append(class_precision)
        recall.append(class_recall)
        f1.append(
            2 * class_precision * class_recall
            / max(class_precision + class_recall, 1e-8)
        )

    return {
        "position_accuracy": correct / max(total, 1),
        "movement_accuracy": correct / max(total, 1),
        "valid_movement_accuracy": valid_correct / max(valid_total, 1),
        "movement_precision": precision,
        "movement_recall": recall,
        "movement_f1": f1,
        "out_of_map_rate": out_of_map / max(total, 1),
        "action_incompatible_rate": action_incompatible / max(free_movement_total, 1),
        "occupied_prediction_rate": occupied_predictions / max(total, 1),
        "false_occupied_prediction_rate": false_occupied_predictions / max(total - event_totals["obstacle"], 1),
        "obstacle_collision_accuracy": obstacle_collision_correct / max(obstacle_collision_total, 1),
        "boundary_collision_accuracy": boundary_collision_correct / max(boundary_collision_total, 1),
        "event_metrics": {
            name: {
                "count": event_totals[name],
                "accuracy": event_correct[name] / max(event_totals[name], 1),
            }
            for name in event_totals
        },
        "confusion_matrix": confusion.tolist(),
    }


@torch.no_grad()
def evaluate_v3_collision(model, loader):
    model.eval()
    total = 0
    correct = 0
    true_positive = 0
    false_positive = 0
    false_negative = 0
    reward_positive_without_done = 0

    for states, actions, next_states, rewards, terminated in loader:
        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        next_states = next_states.to(DEVICE)
        rewards = rewards.to(DEVICE)
        terminated = terminated.to(DEVICE)
        _, _, collision_probabilities, done_probabilities = model.predict_with_collision(
            states, actions
        )
        collision_targets = rewards <= -0.5
        predicted_collision = collision_probabilities >= 0.5
        correct += (predicted_collision == collision_targets).sum().item()
        true_positive += (predicted_collision & collision_targets).sum().item()
        false_positive += (predicted_collision & ~collision_targets).sum().item()
        false_negative += (~predicted_collision & collision_targets).sum().item()
        reward_positive_without_done += (
            (rewards > 0) & (done_probabilities < 0.5)
        ).sum().item()
        total += states.size(0)

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "collision_accuracy": correct / max(total, 1),
        "collision_precision": precision,
        "collision_recall": recall,
        "collision_f1": 2 * precision * recall / max(precision + recall, 1e-8),
        "positive_reward_without_done_rate": reward_positive_without_done / max(total, 1),
    }


@torch.no_grad()
def evaluate_v3_event(model, loader):
    model.eval()
    confusion = np.zeros((4, 4), dtype=np.int64)

    for states, actions, next_states, _, _ in loader:
        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        next_states = next_states.to(DEVICE)
        _, _, event_logits, _ = model(states, actions)
        predicted = event_logits.argmax(dim=-1)
        targets = event_targets(states, next_states, actions)
        for target, prediction in zip(targets.cpu().numpy(), predicted.cpu().numpy()):
            confusion[target, prediction] += 1

    precision = []
    recall = []
    f1 = []
    for class_id in range(4):
        true_positive = confusion[class_id, class_id]
        class_precision = true_positive / max(confusion[:, class_id].sum(), 1)
        class_recall = true_positive / max(confusion[class_id, :].sum(), 1)
        precision.append(class_precision)
        recall.append(class_recall)
        f1.append(
            2 * class_precision * class_recall
            / max(class_precision + class_recall, 1e-8)
        )

    return {
        "event_accuracy": np.trace(confusion) / max(confusion.sum(), 1),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "confusion_matrix": confusion.tolist(),
    }


def save_confusion_matrix(matrix, output_path):
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar(label="Cantidad")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.xticks(range(5), range(5))
    plt.yticks(range(5), range(5))
    plt.title("Matriz de confusión de desplazamientos")
    for row in range(5):
        for column in range(5):
            plt.text(column, row, matrix[row][column], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


@torch.no_grad()
def analyze_position_performance(model, loader):
    """Mide el rendimiento según la casilla actual del agente."""
    model.eval()
    total = np.zeros((8, 8), dtype=np.int64)
    correct = np.zeros((8, 8), dtype=np.int64)
    obstacle_total = np.zeros((8, 8), dtype=np.int64)
    obstacle_correct = np.zeros((8, 8), dtype=np.int64)

    for states, actions, next_states, _, _ in loader:
        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        next_states = next_states.to(DEVICE)
        logits, _, *_ = model(states, actions)
        predicted = logits.argmax(dim=-1)
        targets = movement_targets(states, next_states)
        events = classify_events(states, next_states, actions)

        positions = torch.round(states[:, :2] * 7).long().cpu().numpy()
        predicted = predicted.cpu().numpy()
        targets = targets.cpu().numpy()
        events = events.cpu().numpy()

        for (x, y), prediction, target, event in zip(
            positions, predicted, targets, events
        ):
            total[y, x] += 1
            correct[y, x] += int(prediction == target)
            if event == 1:
                obstacle_total[y, x] += 1
                obstacle_correct[y, x] += int(prediction == 0)

    overall_accuracy = np.divide(
        correct,
        total,
        out=np.zeros_like(correct, dtype=np.float64),
        where=total > 0,
    )
    obstacle_accuracy = np.divide(
        obstacle_correct,
        obstacle_total,
        out=np.zeros_like(obstacle_correct, dtype=np.float64),
        where=obstacle_total > 0,
    )

    return {
        "samples_by_position": total.tolist(),
        "overall_accuracy_by_position": overall_accuracy.tolist(),
        "obstacle_samples_by_position": obstacle_total.tolist(),
        "obstacle_accuracy_by_position": obstacle_accuracy.tolist(),
    }


def save_position_heatmap(matrix, counts, output_path, title):
    values = np.asarray(matrix, dtype=float).copy()
    values[np.asarray(counts) == 0] = np.nan
    plt.figure(figsize=(7, 6))
    plt.imshow(values, cmap="RdYlGn", vmin=0, vmax=1)
    plt.colorbar(label="Exactitud")
    plt.xlabel("X del agente")
    plt.ylabel("Y del agente")
    plt.title(title)
    for y in range(8):
        for x in range(8):
            if not np.isnan(values[y, x]):
                plt.text(x, y, f"{values[y, x]:.0%}", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version",
        choices=("v2", "v3", "v3_collision", "v3_event", "v3_local_event"),
        default="v2",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evalúa un checkpoint existente sin volver a entrenar.",
    )
    args = parser.parse_args()

    version = args.version
    model_class = {
        "v2": WorldModel,
        "v3": WorldModelV3,
        "v3_collision": WorldModelV3Collision,
        "v3_event": WorldModelV3Event,
        "v3_local_event": WorldModelV3LocalEvent,
    }[version]
    loss_function = {
        "v2": world_model_loss,
        "v3": world_model_v3_loss,
        "v3_collision": world_model_v3_collision_loss,
        "v3_event": world_model_v3_event_loss,
        "v3_local_event": world_model_v3_event_loss,
    }[version]
    model_filename = (
        "world_model_v3_collision.pt" if version == "v3_collision"
        else "world_model_v3_event.pt" if version == "v3_event"
        else "world_model_v3_local_event.pt" if version == "v3_local_event"
        else f"world_model_{version}.pt"
    )
    model_path = BASE_DIR / "models" / model_filename
    experiment_dir = BASE_DIR / "experiments" / {
        "v2": "EXP002_random_environment",
        "v3": "EXP004_discrete_dynamics",
        "v3_collision": "EXP004_collision_model",
        "v3_event": "EXP004_event_model",
        "v3_local_event": "EXP007_local_representation",
    }[version]

    print("=" * 60)
    print(f"DreamAI - Entrenamiento del World Model {version.upper()}")
    print("=" * 60)
    print("Dispositivo:", DEVICE)

    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_buffer, val_buffer = collect_experiences()
    train_loader = create_loader(train_buffer, shuffle=True)
    val_loader = create_loader(val_buffer)

    model = model_class().to(DEVICE)

    if args.evaluate_only:
        if not model_path.exists():
            raise FileNotFoundError(f"No existe el checkpoint: {model_path}")

        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        validation_loss = run_epoch(
            model,
            val_loader,
            loss_function=loss_function,
        )["total_loss"]
        experiment_dir.mkdir(parents=True, exist_ok=True)
        results = {
            "version": version,
            "evaluation_only": True,
            "seed": SEED,
            "validation_loss": validation_loss,
        }
        if version in ("v3", "v3_collision", "v3_event", "v3_local_event"):
            results["validation_metrics"] = evaluate_v3(model, val_loader)
            results["position_analysis"] = analyze_position_performance(model, val_loader)
            if version == "v3_collision":
                results["collision_metrics"] = evaluate_v3_collision(model, val_loader)
            if version == "v3_event":
                results["event_metrics"] = evaluate_v3_event(model, val_loader)
            save_confusion_matrix(
                results["validation_metrics"]["confusion_matrix"],
                experiment_dir / "movement_confusion_matrix.png",
            )
            save_position_heatmap(
                results["position_analysis"]["obstacle_accuracy_by_position"],
                results["position_analysis"]["obstacle_samples_by_position"],
                experiment_dir / "obstacle_accuracy_by_position.png",
                "Exactitud de colisiones con obstáculos por posición",
            )
            if version == "v3_event":
                save_confusion_matrix(
                    results["event_metrics"]["confusion_matrix"],
                    experiment_dir / "event_confusion_matrix.png",
                )
        (experiment_dir / "results_corrected.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("Métricas corregidas guardadas en:", experiment_dir / "results_corrected.json")
        return

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_epoch = 0
    keys = ["total_loss", "position_loss", "reward_loss", "done_loss"]
    if version == "v3_collision":
        keys.append("collision_loss")
    if version in ("v3_event", "v3_local_event"):
        keys.append("event_loss")
    history = {"train": {key: [] for key in keys}, "val": {key: [] for key in keys}}

    for epoch in range(EPOCHS):
        train_metrics = run_epoch(model, train_loader, optimizer, loss_function)
        val_metrics = run_epoch(model, val_loader, loss_function=loss_function)

        for key in keys:
            history["train"][key].append(train_metrics[key])
            history["val"][key].append(val_metrics[key])

        print(
            f"Época {epoch + 1:02d}/{EPOCHS} | "
            f"Train: {train_metrics['total_loss']:.6f} | "
            f"Val: {val_metrics['total_loss']:.6f}"
        )

        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)

    old_experiment_dir = EXPERIMENTS_DIR
    globals()["EXPERIMENTS_DIR"] = experiment_dir
    plot_history(history)

    results = {
        "version": version,
        "seed": SEED,
        "maps": NUM_MAPS,
        "train_maps": TRAIN_MAPS,
        "validation_maps": NUM_MAPS - TRAIN_MAPS,
        "experiences_per_map": EXPERIENCES_PER_MAP,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "best_validation_loss": best_val_loss,
        "best_epoch": best_epoch,
    }
    if version in ("v3", "v3_collision", "v3_event", "v3_local_event"):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        results["position_weight"] = 1.0
        results["validation_metrics"] = evaluate_v3(model, val_loader)
        results["position_analysis"] = analyze_position_performance(model, val_loader)
        if version == "v3_collision":
            results["collision_metrics"] = evaluate_v3_collision(model, val_loader)
        if version == "v3_event":
            results["event_metrics"] = evaluate_v3_event(model, val_loader)
        save_confusion_matrix(
            results["validation_metrics"]["confusion_matrix"],
            experiment_dir / "movement_confusion_matrix.png",
        )
        save_position_heatmap(
            results["position_analysis"]["obstacle_accuracy_by_position"],
            results["position_analysis"]["obstacle_samples_by_position"],
            experiment_dir / "obstacle_accuracy_by_position.png",
            "Exactitud de colisiones con obstáculos por posición",
        )
        if version == "v3_event":
            save_confusion_matrix(
                results["event_metrics"]["confusion_matrix"],
                experiment_dir / "event_confusion_matrix.png",
            )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    globals()["EXPERIMENTS_DIR"] = old_experiment_dir

    print("\nEntrenamiento finalizado")
    print("Mejor pérdida de validación:", best_val_loss)
    print("Modelo guardado en:", model_path)
    print("Gráficos guardados en:", experiment_dir)


if __name__ == "__main__":
    main()
