import numpy as np
from ray.rllib.policy.sample_batch import SampleBatch
from environments.observation import ObservationEncoder
from federation.contracts import RolloutResult


class RolloutSampler:
    tracked_metrics = ('power_w', 'delay_ms', 'c2_ms', 'reward')

    def __init__(self, environment, policy, config: dict):
        self.environment = environment
        self.policy = policy
        self.config = config

    def collect(self, plan, round_index: int) -> RolloutResult:
        env, policy = self.environment, self.policy
        horizon = env.episode_steps
        env.set_transmission(plan.delta, plan.precoders, round_index)
        policy.weights = plan.anchor.copy()
        policy.begin_rollout(horizon)

        obs_list = []
        latent_list = []
        act_rew_list = []
        vf_list = []
        totals = {}

        for step in range(horizon):
            obs_list.append(env.observation.copy())
            vf_list.append(ObservationEncoder.critic_features(env, step, horizon))
            actions, _, extra = policy.compute_actions(env.observation)
            env.step_array(actions, emit_dict=False)
            latent_list.append(extra['latent_actions'])
            act_rew_list.append(env.last_metrics['action_reward'].copy())
            for name in self.tracked_metrics:
                if name not in totals:
                    totals[name] = np.zeros_like(env.last_metrics[name])
                totals[name] += env.last_metrics[name]

        vf_list.append(np.zeros_like(vf_list[0]))
        batch = SampleBatch({
            SampleBatch.OBS: np.stack(obs_list, axis=0),
            'latent_actions': np.stack(latent_list, axis=0),
            'action_rewards': np.stack(act_rew_list, axis=0),
            'critic_features': np.stack(vf_list, axis=0),
        })
        return RolloutResult(batch=batch, totals=totals)
