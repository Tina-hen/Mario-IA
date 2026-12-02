import csv
import time
import random
import argparse
import shutil

import numpy as np
import torch
import yaml

from pathlib import Path
from environment.mario_env import create_env
from agents.dqn import DQNAgent
from agents.double_dqn import DoubleDQNAgent
from validation import validate_agent


def train(config_path):

    with open(config_path, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    seed = cfg["seed"]

    # Reproducibilidad
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = cfg["device"]

    if device == "auto":

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if device == "cpu":
        torch.set_num_threads(2)

    print("Dispositivo:", device)

    env = create_env(
    level=cfg["level"],
    max_steps=cfg["max_episode_steps"],
    reward_shaping=cfg.get("reward_shaping", False),
    death_penalty=cfg.get("death_penalty", 100.0),
    success_bonus=cfg.get("success_bonus", 100.0)
)

    env.action_space.seed(seed)

    algorithm = cfg.get("algorithm", "dqn")

    agents = {
        "dqn": DQNAgent,
        "double_dqn": DoubleDQNAgent
    }

    AgentClass = agents[algorithm]

    agent = AgentClass(
        observation_shape=env.observation_space.shape,
        n_actions=env.action_space.n,
        learning_rate=cfg["learning_rate"],
        gamma=cfg["gamma"],
        buffer_size=cfg["buffer_size"],
        batch_size=cfg["batch_size"],
        device=device
    )
    # Cargar un modelo previamente entrenado
    agent.memory.success_fraction = cfg.get(
        "success_fraction", 0.0
        )
    agent.memory.n_step = cfg.get("n_step", 1)
    agent.memory.gamma = cfg["gamma"]

    initial_model = cfg.get("initial_model")

    if initial_model:
        agent.load(initial_model)
        print("Continuando desde:", initial_model)

    # Carpetas de resultados
    run_name = (
    f"{algorithm}_seed{seed}_{time.time_ns()}"
    )

    result_dir = Path("results") / run_name
    model_dir = Path("models") / run_name

    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(
        config_path,
        result_dir / "config.yaml"
    )

    results = []

    validation_results = []

    best_score = (-float("inf"),) * 7

    eval_frequency = cfg.get("eval_frequency", 10000)

    eval_episodes = cfg.get("eval_episodes", 3)

    obs, info = env.reset(seed=seed)

    episode = 0
    episode_reward = 0.0
    episode_steps = 0
    episode_losses = []
    max_x = info.get("x_pos", 0)

    epsilon = cfg["epsilon_start"]

    stuck_steps = 0
    exploration_remaining = 0
    exploration_action = None

    start_time = time.perf_counter()

    try:
        if initial_model:
            metrics = validate_agent(
                agent=agent,
                level=cfg["level"],
                max_steps=cfg["max_episode_steps"],
                episodes=eval_episodes
            )

            best_score = (
                metrics["success_rate"],
                metrics["mean_distance"],
                metrics["mean_powerups"],
                metrics["mean_gameplay_score"],
                metrics["mean_coins"],
                metrics["mean_time"],
                metrics["mean_reward"]
            )

            validation_results.append({
                "algorithm": algorithm,
                "seed": seed,
                "total_steps": 0,
                **metrics
            })

            agent.save(model_dir / "best_model.pt")

            print("VALIDACION INICIAL:", metrics)

        for step in range(1, cfg["total_steps"] + 1):
            # Decaimiento lineal de epsilon
            progress = min(
                step / cfg["epsilon_decay_steps"],
                1.0
            )

            epsilon = (
                cfg["epsilon_start"]
                + progress * (
                    cfg["epsilon_end"]
                    - cfg["epsilon_start"]
                )
            )

            # Seleccionar accion
            # Exploracion adicional ante estancamiento
            if stuck_steps >= 15 and exploration_remaining == 0:

                exploration_action = random.randrange(
                    env.action_space.n
                )

                exploration_remaining = 4
                stuck_steps = 0

            if exploration_remaining > 0:

                action = exploration_action
                exploration_remaining -= 1

            else:

                action = agent.select_action(obs, epsilon)

            # Interactuar con Mario
            next_obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Guardar experiencia
            learning_reward = reward * cfg.get(
                "reward_scale", 1.0
            )

            agent.memory.add(
                obs,
                action,
                learning_reward,
                next_obs,
                terminated,
                truncated
                )

            obs = next_obs

            episode_reward += reward
            episode_steps += 1

            
            current_x = info.get("x_pos", 0)

            if current_x > max_x:
                stuck_steps = 0
            else:
                stuck_steps += 1

            max_x = max(max_x, current_x)

            # Entrenar la red
            if (
                step >= cfg["learning_starts"]
                and step % cfg["train_frequency"] == 0
            ):

                loss = agent.learn()

                if loss is not None:
                    episode_losses.append(loss)

            # Actualizar red objetivo
            if step % cfg["target_update_frequency"] == 0:

                agent.update_target()

            # Fin del episodio
            if terminated or truncated:

                agent.memory.finish_episode(
                    success=bool(info.get("flag_get", False))
                )

                episode += 1

                mean_loss = (
                    float(np.mean(episode_losses))
                    if episode_losses
                    else None
                )

                results.append({
                    "agent": algorithm,
                    "level": cfg["level"],
                    "seed": seed,
                    "episode": episode,
                    "total_steps": step,
                    "episode_steps": episode_steps,
                    "reward": episode_reward,
                    "max_x": max_x,
                    "success": int(
                        info.get("flag_get", False)
                    ),
                    "truncated": truncated,
                    "epsilon": epsilon,
                    "loss": mean_loss,
                    "elapsed_seconds": (
                        time.perf_counter() - start_time
                    )
                })

                print(
                    f"Episodio: {episode} | "
                    f"Paso: {step} | "
                    f"Reward: {episode_reward:.2f} | "
                    f"Distancia: {max_x} | "
                    f"Epsilon: {epsilon:.3f}"
                )

                obs, info = env.reset(
                    seed=seed + episode
                )
                stuck_steps = 0
                exploration_remaining = 0
                exploration_action = None

                episode_reward = 0.0
                episode_steps = 0
                episode_losses = []

                max_x = info.get("x_pos", 0)


            
            if (
                step % eval_frequency == 0
                or step == cfg["total_steps"]
            ):

                metrics = validate_agent(
                    agent=agent,
                    level=cfg["level"],
                    max_steps=cfg["max_episode_steps"],
                    episodes=eval_episodes
                )

                validation_results.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "total_steps": step,
                    **metrics
                })

                print(
                    f"\nVALIDACION | Paso: {step} | "
                    f"Reward: {metrics['mean_reward']:.2f} | "
                    f"Distancia: {metrics['mean_distance']:.2f} | "
                    f"Exito: {metrics['success_rate']:.2f}%"
                )

                score = (
                metrics["success_rate"],
                metrics["mean_distance"],
                metrics["mean_powerups"],
                metrics["mean_gameplay_score"],
                metrics["mean_coins"],
                metrics["mean_time"],
                metrics["mean_reward"]
                )

                if score > best_score:
                    best_score = score

                    agent.save(
                        model_dir / "best_model.pt"
                    )

                    print("Nuevo mejor modelo guardado")

                with open(
                    result_dir / "validation.csv",
                    "w",
                    newline="",
                    encoding="utf-8"
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=validation_results[0].keys()
                    )

                    writer.writeheader()
                    writer.writerows(validation_results)

            
            if step % 1000 == 0:

                agent.save(
                    model_dir / "checkpoint.pt"
                )

                print(
                    f"Progreso: {step}/"
                    f"{cfg['total_steps']}"
                )

    except KeyboardInterrupt:

        print("\nEntrenamiento interrumpido.")

    finally:

        agent.save(model_dir / "dqn_final.pt")

        if results:

            with open(
                result_dir / "training.csv",
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=results[0].keys()
                )

                writer.writeheader()
                writer.writerows(results)

        env.close()

        duration = time.perf_counter() - start_time

        print(f"\nTiempo total: {duration:.2f} s")
        print("Modelo guardado en:", model_dir)
        print("Resultados guardados en:", result_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/dqn.yaml"
    )

    args = parser.parse_args()

    train(args.config)


# .\.venv\Scripts\python.exe train.py --config configs/double_dqn_simple.yaml
# $model = Get-ChildItem models -Directory -Filter "double_dqn_seed*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
# .\.venv\Scripts\python.exe evaluate.py --model "$($model.FullName)\best_model.pt" --level 1-1 --episodes 1 --render

# 