import numpy as np


class TrainingMetrics:
    fields = ['return', 'power_cumulative_w', 'delay_cumulative_mean_ms']
    return_horizon_scale = 500.0

    def __init__(self, config: dict, active: np.ndarray, episode_steps: int):
        self.config = config
        self.active = active
        self.episode_steps = int(episode_steps)
        self.return_scale = float(config.get('return_horizon_scale', self.return_horizon_scale))
        self.count_active = active.sum(axis=-1)
        self.history = np.empty((int(config['rounds']),) + active.shape[:2] + (len(self.fields),))
        self.power_sum = np.zeros(active.shape[:2], dtype=np.float64)
        self.delay_sum = np.zeros(active.shape[:2], dtype=np.float64)

    def average(self, values: np.ndarray) -> np.ndarray:
        return (values * self.active).sum(axis=-1) / self.count_active

    def record(self, t: int, rollout):
        cfg, active = self.config, self.active
        totals = rollout.totals
        H = self.episode_steps

        slot_power = totals['power_w'] / H
        slot_delay = totals['delay_ms'] / H
        power_excess = np.maximum(slot_power - float(cfg['power_budget_w']), 0.0) * active
        delay_excess = np.maximum(slot_delay - float(cfg['delay_budget_ms']), 0.0) * active
        self.power_sum += self.average(power_excess)
        self.delay_sum += self.average(delay_excess)
        eq28_return = self.average(totals['reward']) * (self.return_scale / H)

        self.history[t - 1] = np.stack(
            (eq28_return, self.power_sum / t, self.delay_sum / t),
            axis=-1,
        )
