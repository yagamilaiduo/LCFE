import time
import torch
from common.policy_gradient import FederatedMLPPolicy
from environments.aav_env import AAVMultiAgentEnv
from federation.clients import FederatedClients
from federation.server import FederatedCoordinator
from .artifacts import TrainingArtifacts
from .metrics import TrainingMetrics
from .rollout import RolloutSampler


class TrainingSession:
    def __init__(self, config: dict, output, save_artifacts: bool = True):
        torch.set_num_threads(1)
        self.config = config
        self.started = time.perf_counter()
        self.artifacts = TrainingArtifacts(output) if save_artifacts else None
        self.environment = AAVMultiAgentEnv(config)
        self.policy = FederatedMLPPolicy(
            self.environment.observation_space,
            self.environment.action_space,
            config,
        )
        self.clients = FederatedClients(config, (self.environment.shape[0], self.environment.shape[2]))
        self.coordinator = FederatedCoordinator(
            config, self.environment, self.clients, self.policy.initial_theta
        )
        self.sampler = RolloutSampler(self.environment, self.policy, config)
        self.metrics = TrainingMetrics(config, self.environment.active, self.environment.episode_steps)

    def _warmup_round(self):
        env = self.environment
        env.round = 0
        env.advance_channel()
        env.reset(emit_dict=False)
        plan = self.coordinator.prepare(env, 0)
        rollout = self.sampler.collect(plan, 0)
        self.coordinator.receive(env, plan, rollout, self.policy, 0)

    def advance(self, round_index: int):
        env = self.environment
        env.round = round_index
        env.advance_channel()
        env.reset(emit_dict=False)
        plan = self.coordinator.prepare(env, round_index)
        rollout = self.sampler.collect(plan, round_index)
        self.coordinator.receive(env, plan, rollout, self.policy, round_index)
        self.metrics.record(round_index, rollout)

    def run(self):
        self._warmup_round()
        log_every = max(1, int(self.config['log_every']))
        total_rounds = int(self.config['rounds'])
        for t in range(1, total_rounds + 1):
            self.advance(t)
            if t % log_every == 0 or t == total_rounds:
                values = self.metrics.history[t - 1, :, :, 0].mean(axis=0)
                tag = f'seed {self.config["seeds"][0]} ' if len(self.config['seeds']) == 1 else ''
                print(
                    f'{tag}round {t}/{total_rounds}: '
                    + ', '.join(f'{name}={val:.1f}' for name, val in zip(self.clients.names, values)),
                    flush=True,
                )
        if self.artifacts is not None:
            self.artifacts.save(
                self.config['seeds'],
                self.clients.names,
                self.metrics.fields,
                self.metrics.history,
            )
            elapsed = time.perf_counter() - self.started
            print(f'Saved {self.artifacts.output}; {elapsed:.1f}s', flush=True)
        return self
