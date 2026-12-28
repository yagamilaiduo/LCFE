import numpy as np
from .base import BaseMethod


class DSO(BaseMethod):
    def __init__(self, shape, p, cfg):
        super().__init__(shape, p, cfg)
        self.dual_lr = float(p.get('dual_lr', 0.15))
        self.dual_decay = float(p.get('dual_decay', 0.96))
        self.dual = np.zeros(shape, dtype=np.float64)
        self.d_prev = np.zeros(shape, dtype=np.float64)

    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        h_abs2 = np.maximum(np.abs(h_avail) ** 2, self.min_ch_gain_sq)
        xi_prev = 2.0 * (self.lam ** 2) / h_abs2
        denom = 1.0 + 2.0 * alpha * self.dual[..., None] * (self.gamma_d * xi_prev)
        return self.domain.project(anchor + (alpha / denom) * g_prev)

    def observe(self, d_val, l_val, tx_power, delay_ms, active):
        updated = np.maximum(
            0.0,
            self.dual_decay * self.dual + self.dual_lr * (self.gamma_d * self.d_prev),
        )
        self.dual = np.where(active, updated, 0.0)
        self.d_prev = np.where(active, d_val, 0.0)
