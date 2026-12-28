import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .core import dbm

GROUPS = {
    1: ['LCFE', 'Benchmark', 'CIR', 'DSO', 'LAC', 'OSC'],
    2: ['LCFE', 'CIR', 'DSO', 'LAC', 'OSC'],
    3: ['LCFE', 'CIR', 'DSO', 'LAC', 'OSC'],
    4: ['LCFE', 'LAC', 'single_RL'],
}
STYLES = {
    1: list(zip(['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728', '#8c564b'], ['D', 's', 'o', '^', 'v', '<'], ['-', '--', '-', '--', '-', '--'])),
    2: list(zip(['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728'], ['D', 's', 'o', '^', 'v'], ['-', '--', '-', '--', '-'])),
    3: list(zip(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'], ['D', 's', 'o', '^', 'v'], ['-', '--', '-', '--', '-'])),
    4: list(zip(['#1f77b4', '#2ca02c', '#ff7f0e'], ['D', 's', 'o'], ['-', '--', '-'])),
}
LABELS = {
    1: 'Return',
    2: 'Hard Power Violation(dBm)',
    3: 'Hard Exploratory Delay Violation(ms)',
    4: 'Return',
}
LEGEND_LOC = {
    1: 'lower right',
    2: 'upper right',
    3: 'upper right',
    4: 'lower right',
}
DEFAULT_SETTINGS = {
    '1': {'window': 50, 'marker_step': 750},
    '2': {'window': 50, 'marker_step': 750, 'x_min': 50},
    '3': {'window': 50, 'marker_step': 100, 'x_min': 50},
    '4': {'window': 50, 'marker_step': 750},
}


def moving_average(y, window: int):
    y = np.asarray(y, dtype=float)
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError('window must be a positive integer')
    valid = np.isfinite(y)
    sums = np.concatenate([np.zeros_like(y[:1]), np.cumsum(np.where(valid, y, 0.0), axis=0)])
    counts = np.concatenate([np.zeros_like(y[:1]), np.cumsum(valid, axis=0)])
    center = np.arange(len(y))
    lo = np.maximum(0, center - window // 2)
    hi = np.minimum(len(y), center + (window - 1) // 2 + 1)
    denominator = counts[hi] - counts[lo]
    result = np.divide(sums[hi] - sums[lo], denominator, out=np.full_like(y, np.nan), where=denominator > 0)
    return np.where(valid, result, np.nan)


class HistoryView:
    def __init__(self, history, names, fields, seeds):
        self.history, self.names, self.fields, self.seeds = history, names, fields, seeds
        self.x = np.arange(1, len(history) + 1)

    def values(self, name, key):
        return self.history[:, :, self.names.index(name), self.fields.index(key)]


class HistoryReader:
    def read(self, folder: Path) -> HistoryView:
        with np.load(folder / 'history.npz', allow_pickle=False) as data:
            h = data['history'].copy()
            names = data['methods'].tolist()
            fields = data['fields'].tolist()
            seeds = data['seeds'].tolist()
        if h.ndim != 4 or h.shape[1] != len(seeds) or not np.isfinite(h).all():
            raise ValueError('Expected finite history[round, seed, method, field]')
        return HistoryView(h, names, fields, seeds)


class FigureWriter:
    def __init__(self, out: Path):
        self.out = out

    def save(self, fig, name: str):
        fig.savefig(self.out / f'{name}.png', bbox_inches='tight', dpi=160)
        fig.savefig(self.out / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)


class CurveBuilder:
    def create(self, data: HistoryView, number: int, name: str, setting: dict):
        key = 'power_cumulative_w' if number == 2 else 'delay_cumulative_mean_ms' if number == 3 else 'return'
        values = data.values(name, key)
        limit = min(len(data.x), 2000) if number == 3 else len(data.x)
        smoothed = values[:limit] if setting['window'] == 1 else moving_average(values[:limit], setting['window'])
        mean = smoothed.mean(axis=1)
        if number == 2:
            mean = np.where(mean > 0, dbm(mean), np.nan)
        return data.x[:limit], mean


class MainFigures:
    def __init__(self, data: HistoryView, writer: FigureWriter, figure_start: int = 3):
        self.data, self.writer = data, writer
        self.figure_start = figure_start
        self.builder = CurveBuilder()

    def draw(self, settings: dict):
        for number in GROUPS:
            self._draw_one(number, settings[str(number)])

    def _draw_one(self, number: int, setting: dict):
        fig, ax = plt.subplots(figsize=(8.0, 5.4), constrained_layout=True)
        y_means = []
        x = None
        for name, style in zip(GROUPS[number], STYLES[number]):
            if name not in self.data.names:
                continue
            x, mean = self.builder.create(self.data, number, name, setting)
            x_min = setting.get('x_min', 1)
            vis = mean[x >= x_min]
            vis = vis[np.isfinite(vis)]
            if vis.size:
                y_means.append(vis)
            color, marker, linestyle = style
            marks = np.flatnonzero((x - 1) % setting['marker_step'] == 0).tolist()
            ax.plot(
                x, mean, color=color, lw=2.0, label=name, linestyle=linestyle,
                marker=marker, markevery=marks, markersize=6.5,
                markeredgecolor='#222222', markeredgewidth=0.9,
            )
        if x is None:
            plt.close(fig)
            return
        ax.set_xlabel('Trajectories', fontsize=13, fontweight='bold')
        ax.set_ylabel(LABELS[number], fontsize=13, fontweight='bold')
        ax.tick_params(direction='in', labelsize=11)
        for spine in ax.spines.values():
            spine.set_linewidth(1.3)
        if 'x_min' in setting and x[-1] > setting['x_min']:
            ax.set_xlim(setting['x_min'], x[-1])
        else:
            ax.set_xlim(1, x[-1])
        if number == 2 and y_means:
            all_y = np.concatenate(y_means)
            ax.set_ylim(float(np.min(all_y)) - 1.5, float(np.max(all_y)) + 1.5)
        elif number == 3 and y_means:
            all_y = np.concatenate(y_means)
            ax.set_ylim(0.0, float(np.max(all_y)) * 1.12)
        else:
            ax.margins(x=0.0, y=0.04)
        ax.legend(
            loc=LEGEND_LOC[number],
            fontsize=12 if number != 3 else 11,
            frameon=True,
            facecolor='white',
            edgecolor='#222222',
            framealpha=0.95,
        )
        self.writer.save(fig, f'Fig{number + self.figure_start - 1}')


def render(folder, out=None, style_config=None, window=None, marker_step=None, figure_start=3):
    folder = Path(folder)
    out = Path(out) if out else folder / 'plots'
    settings = (
        json.loads(Path(style_config).read_text(encoding='utf-8'))
        if style_config
        else copy.deepcopy(DEFAULT_SETTINGS)
    )
    for setting in settings.values():
        if window is not None:
            setting['window'] = window
        if marker_step is not None:
            setting['marker_step'] = marker_step
        if not isinstance(setting['window'], int) or setting['window'] < 1 or setting['marker_step'] < 1:
            raise ValueError('window and marker_step must be positive integers')
    data = HistoryReader().read(folder)
    out.mkdir(parents=True, exist_ok=True)
    writer = FigureWriter(out)
    MainFigures(data, writer, figure_start).draw(settings)
    print(f'Saved plots: {out.resolve()}')
