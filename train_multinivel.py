import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from environment.mario_env import create_env
from agents.double_dqn import DoubleDQNAgent
from validation import validate_agent


with open("models/ganador/config.yaml") as f:
    cfg = yaml.safe_load(f)

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

device = "cuda" if torch.cuda.is_available() else "cpu"

levels = ["1-1", "2-1"]
total_steps = 2000000

envs = {
    level: create_env(
        level=level,
        max_steps=cfg["max_episode_steps"],
        reward_shaping=cfg["reward_shaping"],
        death_penalty=cfg["death_penalty"],
        success_bonus=cfg["success_bonus"]
    )
    for level in levels
}

for env in envs.values():
    env.action_space.seed(seed)

agent = DoubleDQNAgent(
    observation_shape=envs["1-1"].observation_space.shape,
    n_actions=envs["1-1"].action_space.n,
    learning_rate=0.000025,
    gamma=0.995,
    buffer_size=50000,
    batch_size=32,
    device=device
)

agent.memory.n_step = 3
agent.memory.gamma = 0.995

agent.load("models/ganador/mario_ganador.pt")

run_name = f"multinivel_{time.time_ns()}"

model_dir = Path("models") / run_name
result_dir = Path("results") / run_name

model_dir.mkdir(parents=True)
result_dir.mkdir(parents=True)

steps_level = {level: 0 for level in levels}
history = []

best_score = (-1, -1, -1)


def validate(step):
    global best_score

    metrics = [
        validate_agent(
            agent=agent,
            level=level,
            max_steps=10000,
            episodes=3
        )
        for level in levels
    ]

    for level, m in zip(levels, metrics):
        history.append({
            "level": level,
            "total_steps": step,
            **m
        })

        print(
            f"VALIDACION | Paso: {step} | "
            f"Nivel: {level} | "
            f"Distancia: {m['mean_distance']:.0f} | "
            f"Exito: {m['success_rate']:.2f}%"
        )

    successes = [m["success_rate"] for m in metrics]

    score = (
        min(successes),
        sum(successes),
        sum(m["mean_distance"] for m in metrics)
    )

    if score > best_score:
        best_score = score
        agent.save(model_dir / "best_model.pt")
        print("Nuevo mejor modelo multinivel")

    pd.DataFrame(history).to_csv(
        result_dir / "validation.csv",
        index=False
    )

    return all(s == 100 for s in successes)


print("Dispositivo:", device)
print("Modelo inicial: Mario ganador")
validate(0)

level = "2-1"
env = envs[level]
obs, info = env.reset(seed=seed)

episode = 0
stuck_steps = 0
exploration_remaining = 0
exploration_action = None
max_x = info.get("x_pos", 0)

try:
    for step in range(1, total_steps + 1):

        epsilon = 0.2 - 0.15 * min(step / 40000, 1)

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

        next_obs, reward, terminated, truncated, info = env.step(action)

        agent.memory.add(
            obs,
            action,
            reward * 0.1,
            next_obs,
            terminated,
            truncated
        )

        obs = next_obs
        steps_level[level] += 1

        x = info.get("x_pos", 0)

        stuck_steps = 0 if x > max_x else stuck_steps + 1
        max_x = max(max_x, x)

        if step >= 3000 and step % 4 == 0:
            agent.learn()

        if step % 1000 == 0:
            agent.update_target()

        if terminated or truncated:

            success = bool(info.get("flag_get", False))
            agent.memory.finish_episode(success)

            episode += 1

            print(
                f"Episodio: {episode} | "
                f"Nivel: {level} | "
                f"Paso: {step} | "
                f"Distancia: {max_x} | "
                f"Exito: {int(success)}"
            )

            # Elegimos el nivel con menos decisiones acumuladas
            level = min(levels, key=lambda l: steps_level[l])

            env = envs[level]
            obs, info = env.reset(seed=seed + episode)

            stuck_steps = 0
            exploration_remaining = 0
            max_x = info.get("x_pos", 0)

        if step % 10000 == 0 or step == total_steps:

            agent.save(model_dir / "latest_model.pt")

            if validate(step):
                print("Ambos niveles superados en validacion")
                break

finally:
    agent.save(model_dir / "final_model.pt")

    for env in envs.values():
        env.close()

    print("Decisiones por nivel:", steps_level)
    print("Modelo guardado en:", model_dir)
    print("Resultados guardados en:", result_dir)