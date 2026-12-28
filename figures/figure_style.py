"""Shared style of the figures. All sizes are printed points; the width is that of the two-column text of an
IEEE page (516 pt)."""

import os, glob, matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_rgba
from matplotlib.patches import FancyBboxPatch, PathPatch, Circle, Rectangle, Polygon, FancyArrowPatch
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# only the packaged Inter, whatever is installed
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != 'Inter']
for f in sorted(glob.glob(os.path.join(HERE, 'fonts', 'Inter_*.ttf'))):
    fm.fontManager.addfont(f)
# inches; insert with \includegraphics[width=\textwidth]
W = 516 / 72.27
TICK, SMALL, LABEL, TITLE, LETTER = 7.6, 7.6, 8.2, 8.4, 9.0
NAVY, VERM, OCHRE, JADE, SLATE, PLUM, INK, GREY, SAND = (
    '#1f3a5f',
    '#b03527',
    '#b27a1c',
    '#2f7465',
    '#4f76a0',
    '#7b4a6b',
    '#23272f',
    '#6f747e',
    '#f1ebdf',
)
WINE, GOLD, GRID = '#5c1f2e', '#d8a441', '#e6e3dc'
mpl.rcParams.update(
    {
        'font.family': 'Inter',
        'font.size': SMALL,
        'axes.labelsize': LABEL,
        'xtick.labelsize': TICK,
        'ytick.labelsize': TICK,
        'legend.fontsize': SMALL,
        'axes.linewidth': 0.65,
        'axes.edgecolor': '#4b5060',
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': '#3a3f4b',
        'ytick.color': '#3a3f4b',
        'xtick.major.size': 2.2,
        'ytick.major.size': 2.2,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.pad': 1.8,
        'ytick.major.pad': 1.6,
        'axes.labelpad': 1.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Inter',
        'mathtext.it': 'Inter:italic',
        'mathtext.bf': 'Inter:semibold',
        'mathtext.cal': 'Inter:italic',
        'mathtext.sf': 'Inter',
        'mathtext.tt': 'Inter',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 600,
        'hatch.linewidth': 0.5,
    }
)
SEQ = LSC.from_list('seq', ['#fbf7ee', '#ecd9ae', '#d49a2f', '#b03527', WINE])
BLUE = LSC.from_list('blue', ['#f7f4ec', '#c5d3df', '#6d8fb3', '#1f3a5f', '#101f38'])
DIV = LSC.from_list('div', ['#1f3a5f', '#6d8fb3', '#dfe5ea', '#fbf8f1', '#efd3c4', '#cf7660', '#a02c22'])
tint = lambda c, a: tuple(1 - a * (1 - np.array(to_rgb(c))))


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + '.pdf'))
    print(name + '.pdf', 'width %.1f mm, height %.1f mm' % tuple(fig.get_size_inches() * 25.4))
