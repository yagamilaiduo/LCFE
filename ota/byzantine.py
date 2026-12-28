from common.core import robust_mask


class ByzantineFilter:
    attack_scale = -1.60

    def __init__(self, config: dict):
        self.config = config
        self.coefficient = float(config['byzantine_threshold_coeff'])
        self.attack_scale = float(config.get('byzantine_attack_scale', self.attack_scale))

    def trusted(self, updates):
        return robust_mask(updates, coefficient=self.coefficient)

    def corrupt(self, gradient, names, agents: int):
        corrupted = gradient.copy()
        bad = int(agents * self.config['byzantine_fraction'])
        if bad > 0:
            for index, name in enumerate(names):
                if name not in ('Benchmark', 'single_RL'):
                    corrupted[:, index, -bad:] *= self.attack_scale
        return corrupted
