# Creamos esto para visualizar el mario en ssh
import argparse
import time
import cv2
import torch

from flask import Flask, Response
from agents.dqn import DQNAgent
from environment.mario_env import create_env
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--level", default="1-1")
args = parser.parse_args()

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"


def generate_frames():

    env = create_env(
        level=args.level,
        render=True,
        reward_shaping=False
    )

    agent = DQNAgent(
        observation_shape=env.observation_space.shape,
        n_actions=env.action_space.n,
        device=device
    )

    agent.load(args.model)
    agent.online_network.eval()

    episode = 1
    total_reward = 0

    obs, info = env.reset(seed=1000)

    try:

        while True:

            action = agent.select_action(
                obs, epsilon=0.0
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            frame = env.render()

            frame = cv2.cvtColor(
                frame, cv2.COLOR_RGB2BGR
            )

            frame = cv2.resize(
                frame,
                (384, 360),
                interpolation=cv2.INTER_NEAREST
            )


            movement = "+".join(
                SIMPLE_MOVEMENT[action]
            )

            cv2.rectangle(
                frame, (0, 0), (384, 60),
                (0, 0, 0), -1
            )

            lines = [
                f"Nivel: {args.level} | Episodio: {episode}",
                f"Accion: {movement}",
                f"Reward: {total_reward:.1f} | X: {info.get('x_pos', 0)}"
            ]

            for i, line in enumerate(lines):

                cv2.putText(
                    frame,
                    line,
                    (8, 15 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

            ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 65]
            )

            if ok:

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )

            time.sleep(0.03)

            if terminated or truncated:

                time.sleep(1)

                episode += 1
                total_reward = 0

                obs, info = env.reset(
                    seed=1000 + episode - 1
                )

    finally:
        env.close()


@app.route("/")
def index():

    return """
    <html>
    <body style="background:#151515;color:white;
                 text-align:center;font-family:Arial">

        <h1>Super Mario - Inteligencia Artificial</h1>
        <p>Evaluacion en directo | Epsilon = 0</p>

        <img src="/video" width="768"
            style="max-width:95%;
                    image-rendering:pixelated;
                    border-radius:8px">

    </body>
    </html>
    """


@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
