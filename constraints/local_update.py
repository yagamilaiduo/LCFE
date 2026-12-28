from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BoxDomain:
    lower: float = -2.0
    upper: float = 2.0

    def project(self, value: np.ndarray) -> np.ndarray:
        return np.clip(value, self.lower, self.upper)


class LCFELocalSolver:
    gamma_d = 0.0029
    gamma_l = 0.00095
    ota_lambda = 204.0
    local_rounds = 5
    delay_update_coeff = 440000.0
    min_ch_gain_sq = 0.16
    theta_max = 2.0

    def __init__(self, config: dict):
        self.gamma_d = float(config.get('gamma_d', self.gamma_d))
        self.gamma_l = float(config.get('gamma_l', self.gamma_l))
        self.lam = float(config.get('ota_lambda', self.ota_lambda))
        self.p_max = float(config['power_budget_w'])
        self.t_max = float(config['delay_budget_ms'])
        self.k_local = int(config.get('local_rounds', self.local_rounds))
        self.c1 = float(config.get('delay_update_coeff', self.delay_update_coeff))
        self.kappa = 0.5 * self.k_local * self.c1
        self.min_ch_gain_sq = float(config.get('min_channel_gain_sq', self.min_ch_gain_sq))
        theta_max = float(config.get('theta_max', self.theta_max))
        self.domain = BoxDomain(-theta_max, theta_max)

    def apply(
        self,
        anchor: np.ndarray,
        gradient: np.ndarray,
        h_prev: np.ndarray,
        queue: np.ndarray,
        c2_prev: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        cand = alpha * gradient
        h_abs2 = np.maximum(np.abs(h_prev) ** 2, self.min_ch_gain_sq)
        pred_power = np.sum((self.lam ** 2 / h_abs2) * (cand ** 2), axis=-1) - self.p_max
        pred_delay = self.k_local * (0.5 * self.c1 * np.sum(cand ** 2, axis=-1) + c2_prev) - self.t_max
        id_active = (pred_power > 0.0).astype(np.float64)[..., None]
        il_active = (pred_delay > 0.0).astype(np.float64)[..., None]
        xi = 2.0 * (self.lam ** 2) / h_abs2
        denom = 1.0 + 2.0 * alpha * queue[..., None] * (
            id_active * self.gamma_d * xi + il_active * self.gamma_l * self.kappa
        )
        step = (alpha / denom) * gradient
        return self.domain.project(anchor + step)
