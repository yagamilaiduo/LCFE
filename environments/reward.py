import numpy as np
from common.core import reward_weights


class EmbodiedReward:
    perception_noise_variance = 0.02

    @staticmethod
    def evaluate(env, sense: np.ndarray, local_delay_ms: np.ndarray, c2_step_ms: np.ndarray, alive: np.ndarray):
        p = env.physics
        cfg = env.config
        k_local = env.local_rounds
        p_max = float(cfg['power_budget_w'])
        t_max = float(cfg['delay_budget_ms'])
        tracking_scale = float(p.get('tracking_scale_m', env.tracking_scale_m))
        noise_var = float(p.get('perception_noise_variance', EmbodiedReward.perception_noise_variance))

        tracking_error = np.linalg.norm(env.target - env.position, axis=-1)
        perception = np.exp(-noise_var / (0.25 + sense))
        r_task = (perception / (1.0 + (tracking_error / tracking_scale) ** 2)) * alive

        r_energy = np.clip(1.0 - env.tx_power / p_max, 0.0, 1.0)
        r_delay = np.clip(1.0 - local_delay_ms / t_max, 0.0, 1.0)
        r_delay_action = np.clip(1.0 - (k_local * c2_step_ms) / t_max, 0.0, 1.0)
        if 'Benchmark' in env.names:
            bench_idx = env.names.index('Benchmark')
            r_energy[:, bench_idx] = 1.0
            r_delay[:, bench_idx] = 1.0
            r_delay_action[:, bench_idx] = 1.0

        wt, we, wl = reward_weights(max(env.round, 1))
        reward = (wt * r_task + we * r_energy + wl * r_delay) * alive
        action_reward = (wt * r_task + wl * r_delay_action) * alive
        return reward, action_reward
