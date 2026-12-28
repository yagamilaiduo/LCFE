from __future__ import annotations
import math
import numpy as np


def reward_weights(t: int) -> np.ndarray:
    w1 = np.array((0.7, 0.15, 0.15), dtype=np.float64)
    w2 = np.array((0.4, 0.30, 0.30), dtype=np.float64)
    w3 = np.array((0.2, 0.40, 0.40), dtype=np.float64)
    if t <= 1200:
        return w1
    if t < 2800:
        u = 0.5 * (1.0 - math.cos(math.pi * (t - 1200) / 1600.0))
        return (1.0 - u) * w1 + u * w2
    if t <= 8500:
        return w2
    if t < 11500:
        u = 0.5 * (1.0 - math.cos(math.pi * (t - 8500) / 3000.0))
        return (1.0 - u) * w2 + u * w3
    return w3


def queue_update(
    q: np.ndarray,
    d: np.ndarray,
    l: np.ndarray,
    eta: float,
    V: float,
    gamma_d: float,
    gamma_l: float,
) -> np.ndarray:
    arrival = np.maximum(gamma_d * d, 0.0) + np.maximum(gamma_l * l, 0.0)
    return np.maximum((1.0 - eta) * q + arrival, V)


def robust_mask(updates: np.ndarray, coefficient: float = 1.5):
    center = np.median(updates, axis=-2)
    distance = np.linalg.norm(updates - center[..., None, :], axis=-1)
    threshold = coefficient * distance.mean(axis=-1)
    mask = distance <= np.maximum(threshold[..., None], 1e-12)
    quorum = (updates.shape[-2] + 1) // 2
    fallback = mask.sum(axis=-1) < quorum
    rank = np.argsort(np.argsort(distance, axis=-1), axis=-1)
    mask = np.where(fallback[..., None], rank < quorum, mask)
    return mask


def transmit_power(delta: np.ndarray, precoder: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(precoder * delta) ** 2, axis=-1)


def dbm(watts: np.ndarray | float) -> np.ndarray | float:
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10.0 * np.log10(np.asarray(watts, dtype=np.float64) * 1000.0)
