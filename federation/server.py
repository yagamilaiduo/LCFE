import numpy as np
from channel.csi_buffer import DelayedCSI
from constraints.local_update import BoxDomain, LCFELocalSolver
from ota.aggregate import TrustedOTAAggregator


class FederatedCoordinator:
    def __init__(self, config: dict, environment, clients, initial_theta: np.ndarray):
        self.config = config
        self.clients = clients
        S, M, N = environment.shape
        D = environment.param_dim
        self.theta = np.broadcast_to(initial_theta[:, None, :], (S, M, D)).copy()
        self.previous_gradient = np.zeros((S, M, N, D), dtype=np.float64)
        self.previous_c2_ms = np.full((S, M, N), 1.50, dtype=np.float64)
        self.csi = DelayedCSI(clients.names)
        self.aggregator = TrustedOTAAggregator(config)
        theta_max = float(config.get('theta_max', LCFELocalSolver.theta_max))
        self.domain = BoxDomain(-theta_max, theta_max)

    def prepare(self, environment, round_index: int):
        h_avail = self.csi.available(environment)
        return self.clients.prepare(
            self.theta,
            self.previous_gradient,
            h_avail,
            environment.channel,
            self.previous_c2_ms,
            environment.active,
            round_index,
        )

    def receive(self, environment, plan, rollout, policy, round_index: int):
        H = environment.episode_steps
        c2_mean = rollout.totals['c2_ms'] / H
        delay_mean = rollout.totals['delay_ms'] / H
        t_max = float(self.config['delay_budget_ms'])
        delay_excess = np.maximum(delay_mean - t_max, 0.0) * environment.active

        gradient = policy.gradients(rollout.batch, environment.active)
        gradient *= environment.active[..., None]
        corrupted = self.clients.filter.corrupt(gradient, self.clients.names, environment.shape[2])

        if round_index == 0:
            self.csi.commit(environment)
            self.previous_gradient = corrupted
            self.previous_c2_ms = c2_mean
            return

        update = self.aggregator.aggregate(
            plan,
            environment,
            gradient,
            self.clients.filter,
            delay_excess_ms=delay_excess,
        )
        self.csi.commit(environment)
        self.theta = self.domain.project(self.theta + update)
        self.clients.feedback(rollout.totals, environment.active, H)
        self.previous_gradient = corrupted
        self.previous_c2_ms = c2_mean
