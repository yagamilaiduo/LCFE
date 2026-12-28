from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TransmissionPlan:
    anchor: np.ndarray
    local: np.ndarray
    precoders: np.ndarray
    rate: float
    delta: np.ndarray


@dataclass(frozen=True)
class RolloutResult:
    batch: object
    totals: dict
