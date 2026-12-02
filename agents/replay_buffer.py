import random
import numpy as np

from collections import deque


class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

        # Memoria adicional de episodios exitosos
        self.success_buffer = deque(maxlen=5000)

        # Experiencias del episodio actual
        self.current_episode = []

        # Proporcion de experiencias exitosas
        self.success_fraction = 0.0

    def add(self, state, action, reward,
            next_state, terminated):

        transition = (
            state,
            action,
            reward,
            next_state,
            terminated
        )

        self.buffer.append(transition)

        if self.success_fraction > 0:
            self.current_episode.append(transition)

    def finish_episode(self, success):

        if success and self.success_fraction > 0:
            self.success_buffer.extend(
                self.current_episode
            )

        self.current_episode.clear()

    def sample(self, batch_size):

        n_success = min(
            int(batch_size * self.success_fraction),
            len(self.success_buffer)
        )

        n_normal = batch_size - n_success

        batch = random.sample(
            self.buffer,
            n_normal
        )

        if n_success > 0:
            batch.extend(
                random.sample(
                    self.success_buffer,
                    n_success
                )
            )

        random.shuffle(batch)

        states, actions, rewards, next_states, dones = (
            zip(*batch)
        )

        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)