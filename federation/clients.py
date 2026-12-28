import numpy as np
from ota.byzantine import ByzantineFilter
from runtime.registry import FACTORY
from .contracts import TransmissionPlan


class FederatedClients:
    def __init__(self, config: dict, shape):
        self.config = config
        methods = config['methods']
        self.names = list(methods)
        self.kernels = {
            name: FACTORY[name](shape, methods[name] if isinstance(methods, dict) else {}, config)
            for name in self.names
        }
        self.filter = ByzantineFilter(config)

    def prepare(self, theta, g_prev, h_avail, h_cur, c2_prev, active, round_index: int) -> TransmissionPlan:
        rate = float(self.config['alpha'])
        S, M, N, D = g_prev.shape
        anchor = np.broadcast_to(theta[:, :, None, :], g_prev.shape).copy()
        local = anchor.copy()
        precoders = np.zeros((S, M, N, D), dtype=np.complex128)
        delta = np.zeros((S, M, N, D), dtype=np.float64)

        for m, name in enumerate(self.names):
            kernel = self.kernels[name]
            if round_index > 0 and name != 'Benchmark':
                local[:, m] = kernel.policy_step(
                    anchor[:, m], g_prev[:, m], h_avail[:, m], c2_prev[:, m], rate
                )
                delta[:, m] = (local[:, m] - anchor[:, m]) * active[:, m, :, None]
                precoders[:, m] = kernel.precoder(h_cur[:, m], delta[:, m])

        if 'Benchmark' in self.names:
            delta[:, self.names.index('Benchmark')] = 0.0
        return TransmissionPlan(
            anchor=anchor,
            local=local,
            precoders=precoders,
            rate=rate,
            delta=delta,
        )

    def feedback(self, totals: dict, active: np.ndarray, horizon: int):
        cfg = self.config
        tx_power = totals['power_w'] / horizon
        delay_ms = totals['delay_ms'] / horizon
        d_val = tx_power - float(cfg['power_budget_w'])
        l_val = delay_ms - float(cfg['delay_budget_ms'])
        for m, name in enumerate(self.names):
            self.kernels[name].observe(
                d_val[:, m], l_val[:, m], tx_power[:, m], delay_ms[:, m], active[:, m]
            )
