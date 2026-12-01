
import gymnasium as gym
import gym_super_mario_bros

from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from environment.wrappers import (
    FrameSkip,
    ResizeRGB,
    FrameStackRGB,
    RewardShaping
)


def create_env(
    level="1-1",
    render=False,
    max_steps=10000,
    preprocess=True,
    reward_shaping=False,
    death_penalty=50.0,
    success_bonus=100.0
):

    env = gym.make(
        f"SuperMarioBros-{level}-v0",
        render_mode="rgb_array" if render else None
    )

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    
    env = gym.wrappers.TimeLimit(
        env,
        max_episode_steps=max_steps
    )

    if reward_shaping:

        env = RewardShaping(
            env,
            death_penalty=death_penalty,
            success_bonus=success_bonus
        )

    env = FrameSkip(env, skip=4)

    if preprocess:

        env = ResizeRGB(
            env,
            width=128,
            height=120
        )

        env = FrameStackRGB(
            env,
            num_frames=4
        )

    return env

# NOTACION: 
#
# Con el nuemro de pasos definimos el truncamiento que se pide en la práctica 
# En este caso ponemos un límite de 10000 pasos
# Es un LIMITE PORVISIONAL, para las primeras  pruebas 