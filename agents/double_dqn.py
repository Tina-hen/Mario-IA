from agents.dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):

    def compute_next_q(self, next_states):

        # La red principal selecciona la accion
        next_actions = self.online_network(
            next_states
        ).argmax(dim=1, keepdim=True)

        # La red objetivo evalua la accion
        next_q = self.target_network(
            next_states
        ).gather(1, next_actions)

        return next_q.squeeze(1)
