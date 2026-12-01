
import gymnasium as gym
import gym_super_mario_bros
import cv2

from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

# Crear entorno
env = gym.make(
    "SuperMarioBros-1-1-v0",
    render_mode="rgb_array"
)

env = JoypadSpace(env, SIMPLE_MOVEMENT)

obs, info = env.reset()

print("Dimensiones:", obs.shape)
print("Acciones:", env.action_space)

try:
    for step in range(5000):

        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        # Convertir RGB a BGR para OpenCV
        frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)

        # Ampliar la imagen sin perder el estilo pixel art
        frame = cv2.resize(
            frame,
            (768, 720),
            interpolation=cv2.INTER_NEAREST
        )

        # Mostrar Mario
        cv2.imshow("Super Mario IA", frame)

        # Pulsar Q para salir
        if cv2.waitKey(16) & 0xFF == ord("q"):
            break

        if terminated or truncated:
            obs, info = env.reset()

finally:
    env.close()
    cv2.destroyAllWindows()

