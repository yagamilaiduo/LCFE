import numpy as np
from baselines.base import BaseMethod
from constraints.local_update import LCFELocalSolver
from constraints.queues import DualBoundedVirtualQueue


class LCFE(BaseMethod):
    queue_eta = 0.006

    def __init__(self, shape, p: dict, cfg: dict):
        super().__init__(shape, p, cfg)
        self.virtual_queue = DualBoundedVirtualQueue.create(
            shape,
            forgetting=float(cfg.get('queue_eta', self.queue_eta)),
            floor=float(cfg['V']),
            gamma_d=self.gamma_d,
            gamma_l=self.gamma_l,
        )
        self.queue = self.virtual_queue.value
        self.local_solver = LCFELocalSolver(cfg)

    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        return self.local_solver.apply(anchor, g_prev, h_avail, self.queue, c2_prev, alpha)

    def observe(self, d_val, l_val, tx_power, delay_ms, active):
        updated = self.virtual_queue.advance(d_val * active, l_val * active)
        self.queue = np.where(active, updated, self.virtual_queue.floor)
        self.virtual_queue.value = self.queue
