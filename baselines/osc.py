import numpy as np
from .base import BaseMethod


class OSC(BaseMethod):
    def __init__(self, shape, p, cfg):
        super().__init__(shape, p, cfg)
        self.power_dual_lr = float(p.get('power_dual_lr', 4.2))
        self.delay_dual_lr = float(p.get('delay_dual_lr', 0.13))
        self.dual_power = np.zeros(shape, dtype=np.float64)
        self.dual_delay = np.zeros(shape, dtype=np.float64)

    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        h_abs2 = np.maximum(np.abs(h_avail) ** 2, self.min_ch_gain_sq)
        xi_cur = 2.0 * (self.lam ** 2) / h_abs2
        denom = 1.0 + 2.0 * alpha * (
            self.dual_power[..., None] * self.gamma_d * xi_cur
            + self.dual_delay[..., None] * self.gamma_l * self.kappa
        )
        return self.domain.project(anchor + (alpha / denom) * g_prev)

    def observe(self, d_val, l_val, tx_power, delay_ms, active):
        act_cnt = np.maximum(active.sum(axis=-1, keepdims=True), 1)
        l_eff = np.broadcast_to(
            (l_val * active).sum(axis=-1, keepdims=True) / act_cnt,
            l_val.shape,
        )
        up_p = np.maximum(0.0, self.dual_power + self.power_dual_lr * (self.gamma_d * d_val))
        up_l = np.maximum(0.0, self.dual_delay + self.delay_dual_lr * (self.gamma_l * l_eff))
        self.dual_power = np.where(active, up_p, 0.0)
        self.dual_delay = np.where(active, up_l, 0.0)
