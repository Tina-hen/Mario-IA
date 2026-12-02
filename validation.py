import numpy as np
import torch

from environment.mario_env import create_env


def validate_agent(agent, level, max_steps, episodes=3):

    env = create_env(
        level=level,
        render=False,
        max_steps=max_steps,
        reward_shaping=False
    )

    rewards = []
    distances = []
    successes = []
    scores = []
    gameplay_scores = []
    coins = []
    powerups = []
    remaining_times = []
    steps_list = []

    status_values = {
        "small": 0,
        "tall": 1,
        "fireball": 2
    }

    previous_mode = agent.online_network.training
    agent.online_network.eval()

    try:
        with torch.no_grad():

            for episode in range(episodes):

                obs, info = env.reset(
                    seed=2000 + episode
                )

                terminated = False
                truncated = False

                total_reward = 0.0
                max_x = info.get("x_pos", 0)

                episode_steps = 0
                episode_powerups = 0
                gameplay_score = info.get("score", 0)

                previous_status = info.get(
                    "status", "small"
                )

                while not (terminated or truncated):

                    state = torch.as_tensor(
                        obs,
                        device=agent.device
                    ).unsqueeze(0)

                    action = agent.online_network(
                        state
                    ).argmax(dim=1).item()

                    obs, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    total_reward += reward
                    episode_steps += 1

                    max_x = max(
                        max_x,
                        info.get("x_pos", 0)
                    )

                    if not info.get("flag_get", False):
                        gameplay_score = info.get(
                            "score", 0
                        )

                    current_status = info.get(
                        "status", "small"
                    )

                    if (
                        status_values.get(current_status, 0)
                        > status_values.get(previous_status, 0)
                    ):
                        episode_powerups += 1

                    previous_status = current_status

                rewards.append(total_reward)
                distances.append(max_x)

                successes.append(
                    int(info.get("flag_get", False))
                )

                scores.append(info.get("score", 0))
                gameplay_scores.append(gameplay_score)
                coins.append(info.get("coins", 0))
                powerups.append(episode_powerups)
                remaining_times.append(info.get("time", 0))
                steps_list.append(episode_steps)

    finally:

        env.close()
        agent.online_network.train(previous_mode)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_distance": float(np.mean(distances)),
        "success_rate": float(np.mean(successes) * 100),

        "mean_score": float(np.mean(scores)),
        "mean_gameplay_score": float(np.mean(gameplay_scores)),
        "mean_coins": float(np.mean(coins)),
        "mean_powerups": float(np.mean(powerups)),
        "mean_time": float(np.mean(remaining_times)),
        "mean_steps": float(np.mean(steps_list))
    }