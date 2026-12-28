import numpy as np
from common.core import transmit_power


class AnalogTransmitter:
    @staticmethod
    def transmit(delta: np.ndarray, precoder: np.ndarray, active: np.ndarray, names: list[str]):
        tx_signal = precoder * delta
        power = transmit_power(delta, precoder) * active
        if 'Benchmark' in names:
            bench_idx = names.index('Benchmark')
            tx_signal[:, bench_idx] = 0.0
            power[:, bench_idx] = 0.0
        return tx_signal, power
