import csv
import time 
import numpy as np 

from pathlib import Path
from environment.mario_env import create_env
from agents.random_agent import RandomAgent


LEVEL = "1-1"
SEEDS = [42, 123, 456]
EPISODES = 30 
MAX_STEPS = 10000

results = []

for seed in SEEDS:

    env = create_env(
        level = LEVEL, 
        max_steps=MAX_STEPS
    )

    env.action_space.seed(seed)

    agent = RandomAgent(env.action_space)

    try:

        for episode in range(EPISODES):
            obs, info = env.reset(seed = seed + episode)

            total_reward = 0 
            steps = 0
            max_x = info.get("x_pos", 0)

            terminated = False 
            truncated = False 

            start_time = time.perf_counter()

            while not (terminated or truncated):
                action = agent.select_action(obs)

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward 
                steps += 1 

                max_x = max(
                    max_x, 
                    info.get("x_pos", 0)
                )

            duration = time.perf_counter() - start_time

            success = int(info.get("flag_get", False))

            results.append({
                "agent" : "random", 
                "level": LEVEL, 
                "seed": seed, 
                "episode" : episode + 1 , 
                "reward" : total_reward, 
                "max_x": max_x, 
                "steps": steps, 
                "success": success, 
                "truncated": truncated, 
                "duration": duration
            })

            print(
                    f"Semilla: {seed} | "
                f"Episodio: {episode + 1} | "
                f"Reward: {total_reward:.2f} | "
                f"Distancia: {max_x} | "
                f"Exito: {success}"
            )
    finally: 
        env.close()
        
# Guardamos resultados

Path("results").mkdir(exist_ok=True)

with open(
    "results/random_baseline.csv", 
    "w", 
    newline= "", 
    encoding= "utf-8", 
) as file: 
    writer = csv.DictWriter(
        file, 
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# Calculamos metricas 

rewards = [r["reward"] for r in results]
distances = [r["max_x"] for r in results]
successes = [r["success"] for r in results]
durations = [r["duration"] for r in results]

print("\n--- RESULTADOS BASELINE ---")

print(f"Episodios: {len(results)}")

print(
    f"Recompensa media: {np.mean(rewards):.2f}"
    f" +/- {np.std(rewards):.2f}"
)

print(
    f"Posicion maxima media: "
    f"{np.mean(distances):.2f}"
)

print(
    f"Tasa de exito: "
    f"{np.mean(successes) * 100:.2f}%"
)

print(
    f"Tiempo total: "
    f"{sum(durations):.2f} segundos"
)

print("\nResultados guardados en results/")



