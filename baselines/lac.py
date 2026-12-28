import numpy as np
from .base import BaseMethod


class LAC(BaseMethod):
    def __init__(self, shape, p, cfg):
        super().__init__(shape, p, cfg)
        self.avg_rate = float(p.get('average_rate', 0.01))
        self.dual_lr = float(p.get('dual_lr', 0.40))
        self.active_subcarrier_fraction = float(p.get('active_subcarrier_fraction', 0.042))
        init_dual = float(p.get('initial_dual', 1.32))
        init_avg = float(p.get('initial_avg_power', 0.35))
        self.dual = np.full(shape, init_dual, dtype=np.float64)
        self.avg_power = np.full(shape, init_avg * self.p_max, dtype=np.float64)

    def precoder(self, h_cur: np.ndarray, delta: np.ndarray = None) -> np.ndarray:
        h_abs2 = np.maximum(np.abs(h_cur) ** 2, self.min_ch_gain_sq)
        if 0.0 < self.active_subcarrier_fraction < 1.0:
            D = h_abs2.shape[-1]
            k_sub = max(1, int(round(self.active_subcarrier_fraction * D)))
            idx_top = np.argpartition(h_abs2, D - k_sub, axis=-1)[..., -k_sub:]
            sub_mask = np.zeros_like(h_abs2, dtype=np.float64)
            np.put_along_axis(sub_mask, idx_top, 1.0, axis=-1)
            if delta is not None:
                base_p = np.sum((delta ** 2) / h_abs2, axis=-1)
                act_p = np.sum(sub_mask * (delta ** 2) / h_abs2, axis=-1)
                alloc_gain = np.sqrt(base_p / np.maximum(act_p, 1e-18))[..., None]
            else:
                alloc_gain = np.sqrt(D / float(k_sub))
            return sub_mask * alloc_gain * self.lam * np.conj(h_cur) / h_abs2
        return self.lam * np.conj(h_cur) / h_abs2

    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        xi_avg = 2.0 * (self.lam ** 2)
        denom = 1.0 + 2.0 * alpha * self.dual[..., None] * (self.gamma_d * xi_avg)
        return self.domain.project(anchor + (alpha / denom) * g_prev)

    def observe(self, d_val, l_val, tx_power, delay_ms, active):
        updated_avg = (1.0 - self.avg_rate) * self.avg_power + self.avg_rate * tx_power
        self.avg_power = np.where(active, updated_avg, self.avg_power)
        updated_dual = np.maximum(
            0.0,
            self.dual + self.dual_lr * self.gamma_d * (self.avg_power - self.p_max),
        )
        self.dual = np.where(active, updated_dual, 0.0)
