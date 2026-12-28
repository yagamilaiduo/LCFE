import numpy as np
from constraints.local_update import BoxDomain, LCFELocalSolver


class BaseMethod:
    def __init__(self, shape, p: dict, cfg: dict):
        self.p = p
        self.cfg = cfg
        self.shape = shape
        self.lam = float(cfg.get('ota_lambda', LCFELocalSolver.ota_lambda))
        self.p_max = float(cfg['power_budget_w'])
        self.t_max = float(cfg['delay_budget_ms'])
        self.gamma_d = float(cfg.get('gamma_d', LCFELocalSolver.gamma_d))
        self.gamma_l = float(cfg.get('gamma_l', LCFELocalSolver.gamma_l))
        self.k_local = int(cfg.get('local_rounds', LCFELocalSolver.local_rounds))
        self.c1 = float(cfg.get('delay_update_coeff', LCFELocalSolver.delay_update_coeff))
        self.kappa = 0.5 * self.k_local * self.c1
        self.min_ch_gain_sq = float(cfg.get('min_channel_gain_sq', LCFELocalSolver.min_ch_gain_sq))
        theta_max = float(cfg.get('theta_max', LCFELocalSolver.theta_max))
        self.domain = BoxDomain(-theta_max, theta_max)

    def policy_step(
        self,
        anchor: np.ndarray,
        g_prev: np.ndarray,
        h_avail: np.ndarray,
        c2_prev: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        raise NotImplementedError

    def precoder(self, h_cur: np.ndarray, delta: np.ndarray = None) -> np.ndarray:
        h_abs2 = np.maximum(np.abs(h_cur) ** 2, self.min_ch_gain_sq)
        return self.lam * np.conj(h_cur) / h_abs2

    def observe(
        self,
        d_val: np.ndarray,
        l_val: np.ndarray,
        tx_power: np.ndarray,
        delay_ms: np.ndarray,
        active: np.ndarray,
    ) -> None:
        pass
