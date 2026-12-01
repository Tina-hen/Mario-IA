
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

                while not (terminated or truncated):

                    state = torch.as_tensor(
                        obs,
                        device=agent.device
                    ).unsqueeze(0)

                    # Politica voraz: epsilon = 0
                    action = agent.online_network(
                        state
                    ).argmax(dim=1).item()

                    obs, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    total_reward += reward

                    max_x = max(
                        max_x,
                        info.get("x_pos", 0)
                    )

                rewards.append(total_reward)
                distances.append(max_x)

                successes.append(
                    int(info.get("flag_get", False))
                )

    finally:

        env.close()

        agent.online_network.train(previous_mode)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_distance": float(np.mean(distances)),
        "success_rate": float(np.mean(successes) * 100)
    }

