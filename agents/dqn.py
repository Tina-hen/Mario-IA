import random
import torch
import torch.nn as nn

from agents.network import QNetwork
from agents.replay_buffer import ReplayBuffer


class DQNAgent:

    def __init__(
        self,
        observation_shape,
        n_actions,
        learning_rate=0.0001,
        gamma=0.99,
        buffer_size=2000,
        batch_size=32,
        device="cpu"
    ):

        self.device = torch.device(device)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size

        # Red principal
        self.online_network = QNetwork(
            observation_shape,
            n_actions
        ).to(self.device)

        # Red objetivo
        self.target_network = QNetwork(
            observation_shape,
            n_actions
        ).to(self.device)

        self.update_target()

        self.target_network.eval()
        self.target_network.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()

        self.memory = ReplayBuffer(buffer_size)

    def select_action(self, state, epsilon):

        # Exploracion
        if random.random() < epsilon:
            return random.randrange(self.n_actions)

        # Explotacion
        state = torch.as_tensor(
            state,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.online_network(state)

            return q_values.argmax(dim=1).item()

    def learn(self):

        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, steps = (
            self.memory.sample(self.batch_size)
        )

        steps = torch.as_tensor(
            steps,
            device=self.device
        )

        states = torch.as_tensor(
            states, device=self.device
        )

        actions = torch.as_tensor(
            actions, device=self.device
        ).unsqueeze(1)

        rewards = torch.as_tensor(
            rewards, device=self.device
        )

        next_states = torch.as_tensor(
            next_states, device=self.device
        )

        dones = torch.as_tensor(
            dones, device=self.device
        )

        # Q(s,a) de la accion realizada
        current_q = self.online_network(
            states
        ).gather(1, actions).squeeze(1)

        # Objetivo de Bellman
        with torch.no_grad():

            next_q = self.compute_next_q(next_states)

            '''target_q = (
                rewards
                + self.gamma * (1 - dones) * next_q
            )'''
            target_q = (
                rewards
                + (self.gamma ** steps) * (1 - dones) * next_q
            )

        # Calcular error
        loss = self.loss_function(
            current_q,
            target_q
        )

        # Actualizar red neuronal
        self.optimizer.zero_grad()

        loss.backward()

        nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        return loss.item()

    def update_target(self):

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

    def save(self, path):

        torch.save(
            self.online_network.state_dict(),
            path
        )

    def load(self, path):

        self.online_network.load_state_dict(
            torch.load(
                path,
                map_location=self.device,
                weights_only=True
            )
        )

        self.update_target()

    def compute_next_q(self, next_states):

        return self.target_network(
            next_states
        ).max(dim=1).values