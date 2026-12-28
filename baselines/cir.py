import numpy as np
from .base import BaseMethod


class CIR(BaseMethod):
    def __init__(self, shape, p, cfg):
        super().__init__(shape, p, cfg)
        self.channel_reg = float(p.get('channel_regularization', 0.001))
        self.power_dual_lr = float(p.get('power_dual_lr', 0.36))
        self.delay_dual_lr = float(p.get('delay_dual_lr', 0.098))
        self.dual_decay = float(p.get('dual_decay', 0.992))
        self.dual_power = np.zeros(shape, dtype=np.float64)
        self.dual_delay = np.zeros(shape, dtype=np.float64)

    def precoder(self, h_cur: np.ndarray, delta: np.ndarray = None) -> np.ndarray:
        h_abs2 = np.maximum(np.abs(h_cur) ** 2, self.min_ch_gain_sq)
        return self.lam * np.conj(h_cur) / (h_abs2 + self.channel_reg)

    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        h_abs2 = np.maximum(np.abs(h_avail) ** 2, self.min_ch_gain_sq)
        xi_reg = 2.0 * (self.lam ** 2) / (h_abs2 + self.channel_reg)
        denom = 1.0 + 2.0 * alpha * (
            self.dual_power[..., None] * self.gamma_d * xi_reg
            + self.dual_delay[..., None] * self.gamma_l * self.kappa
        )
        return self.domain.project(anchor + (alpha / denom) * g_prev)

    def observe(self, d_val, l_val, tx_power, delay_ms, active):
        up_p = np.maximum(
            0.0,
            self.dual_decay * self.dual_power + self.power_dual_lr * (self.gamma_d * d_val),
        )
        up_l = np.maximum(
            0.0,
            self.dual_decay * self.dual_delay + self.delay_dual_lr * (self.gamma_l * l_val),
        )
        self.dual_power = np.where(active, up_p, 0.0)
        self.dual_delay = np.where(active, up_l, 0.0)
