import cv2
import numpy as np

from environment.mario_env import create_env

env = create_env(
    level="1-1",
    render=True)

obs, info = env.reset(seed=42)

print("Forma:", obs.shape)
print("Tipo:", obs.dtype)
print("Acciones:", env.action_space)
print("Valor minimo:", obs.min())
print("Valor maximo:", obs.max())

assert obs.shape == (12, 120, 128)
assert obs.dtype == np.uint8
assert env.observation_space.contains(obs)

try:
    
    for step in range(2000):

        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        # Visualizar el juego original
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

        cv2.imshow("Mario IA", frame)

        if cv2.waitKey(60) & 0xFF == ord("q"):
            break

        if terminated or truncated:
            obs, info = env.reset()

finally:

    env.close()
    cv2.destroyAllWindows()
