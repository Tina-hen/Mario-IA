import random
import numpy as np
from collections import deque


class ReplayBuffer:

    def __init__(self, capacity):

        self.buffer = deque(maxlen=capacity)
        self.success_buffer = deque(maxlen=5000)
        self.current_episode = []

        self.success_fraction = 0.0

        self.n_step = 1
        self.gamma = 0.99
        self.n_step_buffer = deque()

    def add(self, state, action, reward,
            next_state, terminated, truncated=False):

        self.n_step_buffer.append(
            (state, action, reward, next_state, terminated)
        )

        if len(self.n_step_buffer) >= self.n_step:
            self.store_transition()

        if terminated or truncated:
            while self.n_step_buffer:
                self.store_transition()

    def store_transition(self):

        state, action = self.n_step_buffer[0][:2]

        total_reward = 0.0
        steps = 0

        for transition in self.n_step_buffer:

            _, _, reward, next_state, terminated = transition

            total_reward += (self.gamma ** steps) * reward
            steps += 1

            if terminated or steps >= self.n_step:
                break

        transition = (
            state,
            action,
            total_reward,
            next_state,
            terminated,
            steps
        )

        self.buffer.append(transition)

        if self.success_fraction > 0:
            self.current_episode.append(transition)

        self.n_step_buffer.popleft()

    def finish_episode(self, success):

        if success and self.success_fraction > 0:
            self.success_buffer.extend(self.current_episode)

        self.current_episode.clear()

    def sample(self, batch_size):

        n_success = min(
            int(batch_size * self.success_fraction),
            len(self.success_buffer)
        )

        n_normal = batch_size - n_success

        batch = random.sample(self.buffer, n_normal)

        if n_success > 0:
            batch.extend(
                random.sample(self.success_buffer, n_success)
            )

        random.shuffle(batch)

        states, actions, rewards, next_states, dones, steps = (
            zip(*batch)
        )

        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
            np.array(steps, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)