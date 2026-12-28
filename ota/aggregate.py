import numpy as np
from baselines.single_rl import SingleRL
from constraints.local_update import LCFELocalSolver


class TrustedOTAAggregator:
    bandwidth_hz = 10000000.0
    receiver_noise_figure_db = 5.0
    sync_decay = 1.15

    def __init__(self, config: dict):
        self.config = config
        self.lam = float(config.get('ota_lambda', LCFELocalSolver.ota_lambda))
        self.p_max = float(config['power_budget_w'])
        self.sync_decay = float(config.get('ota_sync_decay', self.sync_decay))
        self.rngs = [np.random.default_rng(s + 900000) for s in config['seeds']]
        noise_psd = float(config['noise_psd_dbm_hz'])
        noise_figure = float(config.get('receiver_noise_figure_db', self.receiver_noise_figure_db))
        bandwidth = float(config.get('bandwidth_hz', self.bandwidth_hz))
        self.noise_w = (10.0 ** ((noise_psd + noise_figure - 30.0) / 10.0)) * bandwidth
        methods_cfg = config.get('methods', {})
        single_cfg = methods_cfg.get('single_RL', {}) if isinstance(methods_cfg, dict) else {}
        self.single_batch_size = int(single_cfg.get('local_batch_episodes', SingleRL.local_batch_episodes))
        self.single_acc = None
        self.single_count = 0

    def aggregate(self, plan, env, gradient, byzantine_filter, delay_excess_ms=None) -> np.ndarray:
        names = env.names
        S, M, N, D = plan.delta.shape
        h_cur = env.channel
        lam = self.lam
        noise_w = self.noise_w

        update = np.zeros((S, M, D), dtype=np.float64)

        for m, name in enumerate(names):
            if name == 'Benchmark':
                update[:, m] = plan.rate * gradient[:, m].mean(axis=-2)
            elif name == 'single_RL':
                pa_scale = np.minimum(1.0, np.sqrt(self.p_max / np.maximum(env.tx_power[:, m, 0], 1e-12)))
                step = pa_scale[..., None] * plan.delta[:, m, 0]
                if self.single_batch_size > 1:
                    if self.single_acc is None:
                        self.single_acc = np.zeros((S, D), dtype=np.float64)
                    self.single_acc += step
                    self.single_count += 1
                    if self.single_count >= self.single_batch_size:
                        update[:, m] = self.single_acc / float(self.single_batch_size)
                        self.single_acc.fill(0.0)
                        self.single_count = 0
                else:
                    update[:, m] = step
            else:
                pa_scale = np.minimum(1.0, np.sqrt(self.p_max / np.maximum(env.tx_power[:, m], 1e-12)))
                if delay_excess_ms is not None and self.sync_decay > 0.0:
                    sync_gain = np.exp(-self.sync_decay * np.maximum(delay_excess_ms[:, m], 0.0))
                else:
                    sync_gain = np.ones((S, N), dtype=np.float64)
                eff_delta = plan.delta[:, m] * (pa_scale * sync_gain)[..., None]

                pilot_noise = np.stack([
                    r.normal(0.0, np.sqrt(noise_w) / lam, size=(N, D)) for r in self.rngs
                ])
                pilot = eff_delta + pilot_noise
                mask = byzantine_filter.trusted(pilot)
                n_good = np.maximum(mask.sum(axis=-1), 1)

                tx_signal = plan.precoders[:, m] * eff_delta
                y_t = np.sum((h_cur[:, m] * tx_signal) * mask[..., None], axis=-2)
                z_t = np.stack([
                    r.normal(0.0, np.sqrt(noise_w / 2.0), size=D)
                    + 1j * r.normal(0.0, np.sqrt(noise_w / 2.0), size=D)
                    for r in self.rngs
                ])
                update[:, m] = np.real(y_t + z_t) / (lam * n_good[..., None])

        return update
