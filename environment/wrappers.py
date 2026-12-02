
import gymnasium as gym
import numpy as np
import cv2

from collections import deque


class FrameSkip(gym.Wrapper):

    def __init__(self, env, skip=4):
        super().__init__(env)
        self.skip = skip

    def step(self, action):

        total_reward = 0.0

        for _ in range(self.skip):

            obs, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            total_reward += reward

            if terminated or truncated:
                break

        return (
            obs,
            total_reward,
            terminated,
            truncated,
            info
        )


class ResizeRGB(gym.ObservationWrapper):

    def __init__(self, env, width=128, height=120):

        super().__init__(env)

        self.width = width
        self.height = height

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(3, height, width),
            dtype=np.uint8
        )

    def observation(self, observation):

        image = cv2.resize(
            observation,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA
        )

        # HWC -> CHW
        image = np.transpose(image, (2, 0, 1))

        return image


class FrameStackRGB(gym.Wrapper):

    def __init__(self, env, num_frames=4):

        super().__init__(env)

        self.num_frames = num_frames
        self.frames = deque(maxlen=num_frames)

        channels, height, width = (
            env.observation_space.shape
        )

        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(
                channels * num_frames,
                height,
                width
            ),
            dtype=np.uint8
        )

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.frames.clear()

        for _ in range(self.num_frames):
            self.frames.append(obs.copy())

        return self._get_observation(), info

    def step(self, action):

        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        self.frames.append(obs.copy())

        return (
            self._get_observation(),
            reward,
            terminated,
            truncated,
            info
        )

    def _get_observation(self):

        return np.concatenate(
            list(self.frames),
            axis=0
        )


class RewardShaping(gym.Wrapper):

    def __init__(
        self,
        env,
        death_penalty=50.0,
        success_bonus=100.0
    ):
        super().__init__(env)

        self.death_penalty = death_penalty
        self.success_bonus = success_bonus

        self.max_x = 0
        self.stuck_steps = 0

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.max_x = info.get("x_pos", 0)
        self.stuck_steps = 0
        self.previous_score = info.get("score", 0)
        self.previous_status = info.get("status", "small")

        return obs, info

    def step(self, action):

        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        original_reward = float(reward)
        reward = original_reward
        info = dict(info)

        x = info.get("x_pos", 0)

        # Comprobar si Mario consigue avanzar
        if x > self.max_x:
            self.max_x = x
            self.stuck_steps = 0
        else:
            self.stuck_steps += 1

        # Penalizar el estancamiento prolongado
        if self.stuck_steps >= 120:
            reward -= 0.5

        # Recompensa por completar el nivel
        if info.get("flag_get", False):
            reward += self.success_bonus

        # Penalizacion por muerte
        elif terminated:
            reward -= self.death_penalty

        # Recompensa adicional por puntuacion
        current_score = info.get("score", 0)

        if not info.get("flag_get", False):
            score_gain = max(
                0,
                current_score - self.previous_score
            )

            reward += min(score_gain, 1000) * 0.005

        self.previous_score = current_score

        # Nivel de potenciacion de Mario
        status_values = {
            "small": 0,
            "tall": 1,
            "fireball": 2
        }

        current_status = info.get("status", "small")

        previous_power = status_values.get(
            self.previous_status, 0
        )

        current_power = status_values.get(
            current_status, 0
        )

        # Premiar potenciaciones y penalizar perderlas
        if not terminated:
            reward += 20.0 * (
                current_power - previous_power
            )

        self.previous_status = current_status

        info["original_reward"] = original_reward
        info["shaped_reward"] = reward

        return (
            obs,
            reward,
            terminated,
            truncated,
            info
        )