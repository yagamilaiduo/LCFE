import copy
from dataclasses import dataclass
import json
from pathlib import Path
from .registry import FACTORY

_EXPERIMENT = {
    'rounds': 15000,
    'seeds': [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    'agents': 20,
    'alpha': 0.001,
    'V': 0.1,
    'rician_K': 10.0,
    'noise_psd_dbm_hz': -114.6,
    'byzantine_fraction': 0.1,
    'byzantine_threshold_coeff': 1.5,
    'power_budget_w': 1.0,
    'delay_budget_ms': 10.0,
    'log_every': 1000,
    'methods': ['LCFE', 'Benchmark', 'CIR', 'DSO', 'LAC', 'OSC', 'single_RL'],
}


@dataclass(frozen=True)
class TrainingRequest:
    config: Path | None
    output: Path
    rounds: int | None = None
    seeds: list[int] | None = None
    methods: list[str] | None = None
    workers: int | None = None

    def materialize(self) -> dict:
        config = (
            json.loads(self.config.read_text(encoding='utf-8'))
            if self.config is not None
            else copy.deepcopy(_EXPERIMENT)
        )
        if self.rounds is not None:
            config['rounds'] = int(self.rounds)
        if self.seeds is not None:
            seeds = [int(s) for s in self.seeds]
            if not seeds or len(set(seeds)) != len(seeds):
                raise ValueError('seeds must be nonempty and unique')
            config['seeds'] = seeds
        if self.methods is not None:
            available = list(config['methods'])
            unknown = set(self.methods) - set(available)
            if unknown or not self.methods:
                raise ValueError(f'Unknown or empty methods: {sorted(unknown)}')
            selected = set(self.methods)
            if isinstance(config['methods'], dict):
                config['methods'] = {k: v for k, v in config['methods'].items() if k in selected}
            else:
                config['methods'] = [m for m in available if m in selected]
        if not config['methods'] or set(config['methods']) - set(FACTORY):
            raise ValueError('Unknown or empty method configuration')
        return config
