import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

SYSTEMS = {'odinann': ('OdinANN', '#002060', '^'), 'gps': ('GPS', '#009644', 'D'), 'sep': ('Sep', '#FFC000', 's'),
           'frugalann': ('FrugalANN', '#C00000', 'o')}
STAGES = (('Baseline', '#002060'), ('+VD', '#009644'), ('+PQ pruning', '#7030A0'), ('+CP', '#FFC000'), ('+TKR', '#00B0F0'),
          ('+PQAR', '#C00000'))
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'], 'font.size': 7,
    'mathtext.fontset': 'stix', 'axes.facecolor': 'none', 'axes.formatter.useoffset': False, 'axes.linewidth': .6,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2, 'ytick.major.size': 2, 'lines.linewidth': .9,
    'lines.markersize': 4, 'lines.markeredgecolor': 'black', 'lines.markeredgewidth': .5, 'patch.edgecolor': 'black',
    'patch.force_edgecolor': True, 'patch.linewidth': .5, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def args(usage):
    if len(sys.argv) != 3:
        sys.exit('usage: ' + usage + ' DATA_DIR FIGURE_DIR')
    return Path(sys.argv[1]), Path(sys.argv[2])


def rows(path, **match):
    with open(path) as f:
        out = list(csv.DictReader(f, delimiter=',' if str(path).endswith('.csv') else '\t'))
    return [r for r in out if all(r.get(k) == str(v) for k, v in match.items())]


def value(path, column, **match):
    found = rows(path, **match)
    if len(found) != 1:
        sys.exit('%s: %d rows with %s' % (path, len(found), match))
    return float(found[0][column])


def figure(width, height):
    fig = plt.figure(figsize=(width / 72, height / 72))
    fig.patch.set_alpha(0)
    return fig


def axes(fig, left, bottom, width, height, grid=True):
    w, h = fig.get_figwidth() * 72, fig.get_figheight() * 72
    ax = fig.add_axes((left / w, bottom / h, width / w, height / h))
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis='y', color='.8', linewidth=.5, linestyle=(0, (3, 2)))
    ax.tick_params(axis='both', pad=1.5)
    return ax


def yaxis(ax, top, step, short=False):
    ax.set_ylim(0, top)
    ax.set_yticks([i * step for i in range(round(top / step) + 1)])
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '0' if y == 0 else '%gK' % (y / 1000)) if short
                                 else ticker.StrMethodFormatter('{x:g}'))


def fit(top, step, values):
    return max(top, step * -(-max(values) // step))


def bars(ax, values, colors, width=.65):
    ax.bar(range(len(values)), values, width=width, color=colors)
    ax.set_xlim(-.55, len(values) - .45)
    ax.set_xticks([])


def legend(fig, handles, labels, x=.5, y=.99, **kw):
    kw = dict(dict(ncol=len(labels), handlelength=1.6, handletextpad=.4, columnspacing=1.2), **kw)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(x, y), frameon=False, borderaxespad=0, borderpad=0, **kw)


def patches(colors, linewidth=.3):
    return [Patch(facecolor=c, edgecolor='black', linewidth=linewidth) for c in colors]


def lines(styles):
    return [Line2D([], [], **s) for s in styles]


def save(fig, path, height=None):
    """Saves the figure as PDF without its blank bottom, keeping HEIGHT points from the top or down to 1.5 points below
    the lowest axes."""
    fig.canvas.draw()
    bottom = min(ax.get_tightbbox(fig.canvas.get_renderer()).y0 for ax in fig.axes) / fig.dpi - 1.5 / 72
    if height is not None:
        bottom = fig.get_figheight() - height / 72
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches=Bbox.from_extents(0, max(0, bottom), fig.get_figwidth(), fig.get_figheight()),
                pad_inches=0, metadata={'CreationDate': None})
    plt.close(fig)
    print(path)
