
import argparse
import csv
import time

import cv2
import numpy as np
import torch

from pathlib import Path
from environment.mario_env import create_env
from agents.dqn import DQNAgent
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT


def evaluate(model_path, level, episodes, render):

    torch.set_num_threads(2)

    env = create_env(
        level=level,
        render=render,
        max_steps=10000
    )

    agent = DQNAgent(
        observation_shape=env.observation_space.shape,
        n_actions=env.action_space.n,
        device="cpu"
    )

    # Cargar modelo entrenado
    agent.load(model_path)
    agent.online_network.eval()

    results = []
    stop = False

    try:

        for episode in range(episodes):

            obs, info = env.reset(seed=1000 + episode)

            terminated = False
            truncated = False

            total_reward = 0.0
            steps = 0
            max_x = info.get("x_pos", 0)

            start = time.perf_counter()

            while not (terminated or truncated):

                # Sin exploracion aleatoria
                action = agent.select_action(
                    obs,
                    epsilon=0.0
                )
                if steps % 30 == 0:
                    print(
                        "Accion:", COMPLEX_MOVEMENT[action],
                        "| Posicion X:", info.get("x_pos")
                    )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                steps += 1

                max_x = max(
                    max_x,
                    info.get("x_pos", 0)
                )

                if render:

                    frame = env.render()

                    frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_RGB2BGR
                    )

                    frame = cv2.resize(
                        frame,
                        (768, 720),
                        interpolation=cv2.INTER_NEAREST
                    )

                    cv2.imshow(
                        f"Mario IA - Nivel {level}",
                        frame
                    )

                    if cv2.waitKey(40) & 0xFF == ord("q"):

                        stop = True
                        break

            if stop:
                break

            success = int(info.get("flag_get", False))

            results.append({
                "agent": (
                        "double_dqn"
                        if Path(model_path).parent.name.startswith("double_dqn")
                        else "dqn"
                    ),
                "level": level,
                "episode": episode + 1,
                "seed": 1000 + episode,
                "reward": total_reward,
                "max_x": max_x,
                "steps": steps,
                "success": success,
                "truncated": truncated,
                "duration": time.perf_counter() - start
            })

            print(
                f"Episodio: {episode + 1} | "
                f"Reward: {total_reward:.2f} | "
                f"Distancia: {max_x} | "
                f"Exito: {success}"
            )

    finally:

        env.close()

        if render:
            cv2.destroyAllWindows()

    if not results:

        print("No hay episodios completados.")
        return

    rewards = [r["reward"] for r in results]
    distances = [r["max_x"] for r in results]
    successes = [r["success"] for r in results]

    print("\n--- RESULTADOS DE EVALUACION ---")

    print("Nivel:", level)
    print("Episodios:", len(results))

    print(
        f"Recompensa: {np.mean(rewards):.2f}"
        f" +/- {np.std(rewards):.2f}"
    )

    print(
        f"Distancia media: {np.mean(distances):.2f}"
    )

    print(
        f"Tasa de exito: "
        f"{np.mean(successes) * 100:.2f}%"
    )

    # Guardar resultados
    run_name = Path(model_path).parent.name

    output = Path("results") / run_name

    output.mkdir(parents=True, exist_ok=True)

    csv_path = output / (
        f"evaluation_{level}_{time.time_ns()}.csv"
    )

    with open(
        csv_path,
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

    print("Resultados guardados en:", csv_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    parser.add_argument(
        "--level",
        default="1-1"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    args = parser.parse_args()

    evaluate(
        args.model,
        args.level,
        args.episodes,
        args.render
    )
