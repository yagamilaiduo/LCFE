import argparse
from pathlib import Path
from common.plotting import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', nargs='?', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--style-config', type=Path)
    parser.add_argument('--window', type=int)
    parser.add_argument('--marker-step', type=int)
    parser.add_argument('--figure-start', type=int, default=3)
    args = parser.parse_args()
    render(args.folder, args.out, args.style_config, args.window, args.marker_step, args.figure_start)


if __name__ == '__main__':
    main()
