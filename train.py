import argparse
from pathlib import Path
from runtime.options import TrainingRequest
from training import run


def execute(request: TrainingRequest):
    return run(
        request.materialize(),
        request.output,
        workers=request.workers,
    )


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, default=root / 'results')
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--seeds', '--seed', dest='seeds', nargs='+', type=int)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    execute(
        TrainingRequest(
            args.config,
            args.out,
            args.rounds,
            args.seeds,
            args.methods,
            args.workers,
        )
    )


if __name__ == '__main__':
    main()
