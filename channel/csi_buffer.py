import numpy as np


class DelayedCSI:
    def __init__(self, names: list[str]):
        self.names = names
        self.previous = None

    def available(self, environment) -> np.ndarray:
        current = environment.channel
        available = current.copy() if self.previous is None else self.previous.copy()
        for index, name in enumerate(self.names):
            if name in ('OSC', 'Benchmark'):
                available[:, index] = current[:, index]
        return available

    def commit(self, environment) -> np.ndarray:
        self.previous = environment.channel.copy()
        return self.previous
