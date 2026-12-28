from concurrent.futures import ProcessPoolExecutor
import copy
import time
import numpy as np
from execution.artifacts import TrainingArtifacts
from execution.session import TrainingSession


def _run_single_seed(args):
    cfg, seed = args
    single_cfg = copy.deepcopy(cfg)
    single_cfg['seeds'] = [seed]
    session = TrainingSession(single_cfg, output=None, save_artifacts=False)
    session.run()
    return dict(
        names=session.clients.names,
        fields=session.metrics.fields,
        history=session.metrics.history,
    )


def run(cfg: dict, output, workers: int | None = None):
    num_workers = 1 if workers is None else max(1, int(workers))
    seeds = list(cfg['seeds'])

    if num_workers == 1 or len(seeds) == 1:
        session = TrainingSession(cfg, output)
        return session.run()

    started = time.perf_counter()
    artifacts = TrainingArtifacts(output)
    max_workers = min(num_workers, len(seeds))
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_run_single_seed, [(cfg, s) for s in seeds]))

    names = results[0]['names']
    fields = results[0]['fields']
    history = np.concatenate([r['history'] for r in results], axis=1)
    elapsed = time.perf_counter() - started
    artifacts.save(cfg['seeds'], names, fields, history)
    print(f'Saved {artifacts.output}; {elapsed:.1f}s ({max_workers} workers)', flush=True)
    return dict(history=history)
