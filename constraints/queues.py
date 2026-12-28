from dataclasses import dataclass
import numpy as np
from common.core import queue_update


@dataclass
class DualBoundedVirtualQueue:
    value: np.ndarray
    forgetting: float
    floor: float
    gamma_d: float
    gamma_l: float

    @classmethod
    def create(cls, shape, forgetting: float, floor: float, gamma_d: float, gamma_l: float):
        return cls(
            value=np.full(shape, floor, dtype=np.float64),
            forgetting=float(forgetting),
            floor=float(floor),
            gamma_d=float(gamma_d),
            gamma_l=float(gamma_l),
        )

    def advance(self, power_residual: np.ndarray, delay_residual: np.ndarray) -> np.ndarray:
        self.value = queue_update(
            self.value,
            power_residual,
            delay_residual,
            eta=self.forgetting,
            V=self.floor,
            gamma_d=self.gamma_d,
            gamma_l=self.gamma_l,
        )
        return self.value
