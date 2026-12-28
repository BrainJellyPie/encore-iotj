"""Result figures (Figs. 2 to 6 and S1) from figure_data.json. usage: python make_result_figures.py
[rehearsal curves fleet conditions tasks detail]"""

import os, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import *
import matplotlib.patheffects as pe

D = json.load(open(os.path.join(HERE, 'figure_data.json')))
EN, SF, PE, LF, LD, FH, DP, EF = (
    'ENCORE',
    'Coded subspace',
    'Priority encoding',
    'Coded low-rank factors',
    'Low-rank factors, trained with losses',
    'FHDnn',
    'DPU',
    'ENCORE, fountain code',
)
PR = 'Prepared'
C = {EN: VERM, SF: NAVY, PE: JADE, LF: OCHRE, LD: GREY, FH: PLUM, DP: SLATE, EF: '#cf7660', PR: '#4f86b8'}
S = {
    EN: '-',
    SF: (0, (5, 1.4)),
    PE: (0, (3, 1.2, 1, 1.2)),
    LF: (0, (1.2, 1.1)),
    LD: (0, (2.4, 1)),
    FH: '-',
    DP: (0, (4, 1, 1, 1, 1, 1)),
    EF: (0, (6, 1.3)),
    PR: '-',
}
M = {EN: 'o', SF: 's', PE: '^', LF: 'v', PR: 'D'}
TASK = dict(
    kws35='keyword',
    reloc='wearable',
    insect='insect',
    bearing='bearing',
    har='activity',
    mhealth='wrist',
    wisdm='watch',
)
k = np.arange(1, 41)
DOT = (0, (1, 1.6))


def short(v, _=0):  # a tick that two decimals cannot show is an error
    assert abs(v * 100 - round(v * 100)) < 1e-6, v
    return f'{v:.2f}'


def panels(
    h, xs, bottom, top
):  # figure of the full text width; xs = (left, width) of every panel in points, bottom and top margins in points
    f = plt.figure(figsize=(W, h / 72))
    w = W * 72
    return f, [f.add_axes([a / w, bottom / h, b / w, (h - bottom - top) / h]) for a, b in xs]


def letter(ax, s, t, dx):
    ax.annotate(
        f'({s})',
        (0, 1),
        xycoords='axes fraction',
        xytext=(dx, 3.2),
        textcoords='offset points',
        fontsize=LETTER,
        fontweight='bold',
        va='bottom',
    )
    ax.annotate(
        t,
        (0, 1),
        xycoords='axes fraction',
        xytext=(dx + (12.6 if s == 'f' else 14.5), 3.4),
        textcoords='offset points',
        fontsize=TITLE,
        fontweight='semibold',
        va='bottom',
    )


def logk(ax, t=(1, 2, 4, 8, 16, 40)):
    ax.set_xscale('log', base=2)
    ax.set_xticks(t)
    ax.set_xticklabels([str(q) for q in t])
    ax.minorticks_off()


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def fade(ax, x, y, c, y0, a):
    im = ax.imshow(
        np.linspace(0, 1, 128)[:, None],
        extent=(min(x), max(x), y0, max(y)),
        origin='lower',
        aspect='auto',
        cmap=LSC.from_list('u', [to_rgba(c, 0), to_rgba(c, a)]),
        zorder=1,
    )
    im.set_clip_path(Polygon(np.r_[np.c_[x, y], [[x[-1], y0], [x[0], y0]]], transform=ax.transData))


def bar(ax, x0, x1, y, h, c, lo=0.25, hatch=None):
    g = np.linspace(lo, 0.85, 96)[:: 1 if x1 > x0 else -1]
    a, b = sorted((x0, x1))
    ax.imshow(
        np.array([tint(c, v) for v in g])[None],
        extent=(a, b, y - h / 2, y + h / 2),
        origin='lower',
        aspect='auto',
        zorder=3,
        interpolation='bilinear',
    )
    ax.add_patch(Rectangle((a, y - h / 2), b - a, h, fill=False, ec=c, lw=0.6, zorder=3.1))
    hatch and ax.add_patch(
        Rectangle((a, y - h / 2), b - a, h, fill=False, ec=tint('#ffffff', 1), lw=0, hatch=hatch, zorder=3.05)
    )


HALO = [pe.withStroke(linewidth=2.4, foreground='white')]


def point(ax, x, y, m, c=None, s=3.6, z=8, **q):
    ax.plot(x, y, m, ms=s, mfc='white', mec=c, mew=1.1, zorder=z, **q)


def curve(ax, d, ms):
    q = D['curves'][d]
    mu, sd = np.array(q['mean'][EN]), np.array(q['sd'])
    lo = min([q['base'], (mu - sd).min()] + [min(q['mean'][m]) for m in ms])
    hi = max([q['full'], (mu + sd).max()] + [max(q['mean'][m]) for m in ms])
    lo, hi = lo - 0.06 * (hi - lo), hi + 0.05 * (hi - lo)
    grid(ax)
    ax.axhspan(lo, q['base'], color=SAND, lw=0, zorder=0)
    ax.axhline(q['full'], color=INK, lw=0.9, ls=DOT, zorder=2)
    for m in ms:
        ax.plot(
            k,
            q['mean'][m],
            color=C[m],
            lw=1.25,
            ls=S[m],
            zorder=4,
            drawstyle='steps-post' if m in (SF, PE, LF, PR) else 'default',
        )
    ax.fill_between(k, mu - sd, mu + sd, color=VERM, alpha=0.20, lw=0, zorder=5)
    [ax.plot(k, mu + e * sd, color=VERM, lw=0.45, alpha=0.75, zorder=5.1) for e in (-1, 1)]
    ax.plot(k, mu, color=VERM, lw=1.8, zorder=7)
    z = [1, 2, 4, 8, 16, 40]
    point(ax, z, mu[np.array(z) - 1], 'o', VERM, 3.3, clip_on=False)
    logk(ax)
    ax.set_xlim(0.93, 41.5)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(short)
    ax.set_ylabel('Test accuracy')


def key(m, mark=False, lw=1.5):
    return plt.Line2D(
        [],
        [],
        color=C[m],
        ls=S[m],
        lw=2 if m == EN else lw,
        marker=M.get(m) if mark or m == EN else None,
        ms=3.8,
        mfc='white',
        mew=1.1,
    )


RATE = lambda v, _=0: f'{v:.2f}'


def fig_rehearsal():
    f, g = panels(150, [(32, 100), (236, 86), (361, 57), (450, 64)], 25.5, 14.5)
    ax = g[0]
    T = list(D['joint']['random']['tasks'])
    grid(ax)
    for n, c, ls, mk in (('random', NAVY, S[SF], 's'), ('rehearsed', VERM, '-', 'o')):
        q = D['joint'][n]
        Y = np.array([q['tasks'][d] for d in T])
        [ax.plot(q['k'], y, color=c, lw=0.7, alpha=0.40, zorder=3) for y in Y]
        ax.plot(q['k'], Y.mean(0), color=c, lw=1.8, ls=ls, zorder=6)
        point(ax, q['k'], Y.mean(0), mk, c, clip_on=False)
    logk(ax)
    ax.set_xlim(0.93, 43)
    ax.set_ylim(-3, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Packets of the update')
    ax.set_ylabel('Recovered improvement (%)')
    letter(ax, 'a', 'Size of an update', -31.5)
    ax.annotate(
        'after\nrehearsal',
        (2.05, 80.5),
        xytext=(5.2, 40),
        color=VERM,
        va='center',
        ha='center',
        linespacing=1.0,
        path_effects=HALO,
        zorder=9,
        arrowprops=dict(arrowstyle='-', color=VERM, lw=0.7, shrinkA=0, shrinkB=3),
    )
    ax.text(
        42,
        12,
        'random\nsubspace',
        color=NAVY,
        ha='right',
        va='center',
        linespacing=1.0,
        path_effects=HALO,
        zorder=9,
    )
    ax = g[1]
    N = [
        ('no rehearsal', 'no rehearsal'),
        ('prepared model', 'prepared model'),
        ('untrained decoder', 'untrained decoder'),
        ('principal directions', 'principal directions'),
        ('only model rehearsed', 'only model rehearsed'),
        ('only decoder rehearsed', 'only decoder rehearsed'),
    ]
    grid(ax, 'x')
    for y, (n, _) in zip(range(len(N))[::-1], N):
        for d, c, e, mk, hh in (('kws35', PLUM, 0.2, 'o', None), ('reloc', OCHRE, -0.2, 'D', '/////')):
            v = D['controls'][n][d]
            bar(ax, 0, np.mean(v), y + e, 0.36, c, 0.30, hh)
            ax.plot(v, [y + e] * len(v), mk, ms=2.5 if mk == 'o' else 2.3, color=INK, mew=0, zorder=6)
    a = [q for n, _ in N for z in D['controls'][n].values() for q in z]
    ax.set_aspect('auto')
    ax.set_xlim(min(a) * 1.05, max(0.2, max(a) * 1.9))
    ax.set_ylim(-0.55, len(N) - 0.45)
    ax.axvline(0, color=VERM, lw=1.3, zorder=5)
    ax.set_yticks(range(len(N))[::-1])
    ax.set_yticklabels([b for _, b in N])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Change from ENCORE (points)')
    letter(ax, 'b', 'Controls', -92)
    h = [
        Rectangle((0, 0), 1, 1, fc=tint(PLUM, 0.6), ec=PLUM, lw=0.6),
        (
            Rectangle((0, 0), 1, 1, fc=tint(OCHRE, 0.6), ec='white', lw=0, hatch='/////'),
            Rectangle((0, 0), 1, 1, fill=False, ec=OCHRE, lw=0.6),
        ),
    ]
    ax.legend(
        h,
        ['keyword', 'wearable'],
        loc='lower right',
        bbox_to_anchor=(1.04, 1.02),
        ncols=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.1,
        borderpad=0.1,
    )
    ax = g[2]
    q = D['number']
    grid(ax)
    [ax.plot(range(3), y, color=VERM, lw=0.7, alpha=0.5, zorder=3) for y in q['seeds']]
    m = np.mean(q['seeds'], 0)
    ax.plot(range(3), m, color=VERM, lw=1.8, zorder=6)
    point(ax, range(3), m, 'o', VERM)
    ax.axhline(q['none'], color='#565b66', lw=1.1, ls=(0, (4, 1.5)), zorder=4)
    ax.text(2.12, q['none'] - 0.0025, 'no rehearsal', color='#565b66', ha='right', va='top')
    ax.set_xticks(range(3))
    ax.set_xticklabels(q['x'])
    ax.set_xlim(-0.15, 2.15)
    ax.set_ylim(q['none'] - 0.017, max(max(y) for y in q['seeds']) + 0.008)
    ax.set_xlabel('Invented changes')
    ax.set_ylabel('Mean fleet accuracy')
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(short)
    letter(ax, 'c', 'Variety', -29)
    ax = g[3]
    K_ = D['kinds']
    grid(ax)
    X_ = {'none': 0, 'one': 1, 'both': 2}
    for d, x0, c, mk in (('reloc', 0, OCHRE, 'D'), ('har', 3.7, JADE, 's')):
        for n, x in X_.items():
            v = 100 * (np.array(K_[d][n]) - np.mean(K_[d]['none']))
            ax.bar(
                x0 + x,
                v.mean(),
                0.78,
                color=tint(c, dict(none=0.2, one=0.45, both=0.85)[n]),
                ec=c,
                lw=0.7,
                zorder=3,
            )
            ax.plot([x0 + x] * len(v), v, mk, ms=2.4, color=INK, mew=0, zorder=6)
    ax.text(
        1.35, 0.995, 'wearable', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=SMALL
    )
    ax.text(4.55, 4.1, 'activity', ha='center', va='center', fontsize=SMALL, path_effects=HALO, zorder=9)
    ax.axhline(0, color=INK, lw=0.7, zorder=4)
    ax.set_ylim(None, ax.get_ylim()[1] * 1.13)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    ax.set_xticks([0, 1, 2, 3.7, 4.7, 5.7])
    ax.set_xticklabels(['none', 'one', 'both'] * 2, rotation=50, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Change (points)')
    letter(ax, 'd', 'Kinds rehearsed', -29)
    save(f, 'fig_rehearsal')


def fig_curves():
    f, g = panels(162, [(33 + i * 100.6, 72.5) for i in range(5)], 24, 38.5)
    for i, d in enumerate(('kws35', 'reloc', 'insect', 'bearing', 'har')):
        curve(g[i], d, (DP, FH, LF, PE, SF, PR))
        g[i].set_ylabel('Test accuracy' if i == 0 else '')
        letter(g[i], 'abcde'[i], D['curves'][d]['name'], -30 if i == 0 else -23)
    f.text(
        (33 + 2 * 100.6 + 36.2) / W / 72,
        2 / 162,
        'Packets received',
        ha='center',
        va='bottom',
        fontsize=LABEL,
    )
    L = [
        (key(EN), 'ENCORE, mean ± SD'),
        (key(PR), 'coded subspace, prepared model'),
        (key(SF), 'coded subspace'),
        (key(PE), 'PET'),
        (key(LF), 'coded low-rank factors'),
        (key(FH), FH),
        (key(DP), DP),
        (plt.Line2D([], [], color=INK, lw=0.9, ls=DOT), 'full training'),
        (Rectangle((0, 0), 1, 1, fc=SAND, ec='#cfc6b2', lw=0.4), 'below outdated model'),
    ]
    f.legend(
        *zip(*L),
        ncol=5,
        loc='upper left',
        bbox_to_anchor=(0.0, 1.012),
        columnspacing=0.85,
        handlelength=1.9,
        handletextpad=0.45,
        labelspacing=0.22,
        borderpad=0.1,
    )
    save(f, 'fig_curves')


def fig_fleet():
    f, g = panels(156, [(33, 97), (169, 89), (296, 89), (423, 86)], 25.5, 29)
    ax = g[0]
    R = np.array(D['reception'])
    cum = np.cumsum(R, 1)
    cm = LSC.from_list('r', [tint(GOLD, 0.45), GOLD, VERM, WINE])
    I = np.full(R.shape + (3,), tint(NAVY, 0.05))
    I[R > 0] = cm(np.clip(np.log2(cum[R > 0]) / 5, 0, 1))[:, :3]
    ax.imshow(I, aspect='auto', extent=(0.5, 40.5, 100, 0), interpolation='nearest')
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_xlabel('Broadcast slot')
    ax.set_ylabel('Links, best to worst (%)')
    letter(ax, 'a', 'Measured losses', -33)
    n = np.arange(41)
    for ax, d, l in ((g[1], 'kws35', 'b'), (g[2], 'reloc', 'c')):
        Y = D['broadcast'][d]
        b, full = D['curves'][d]['base'], D['curves'][d]['full']
        lo = b - 0.04 * (full - b)
        hi = max(Y[EN]) + 0.10 * (max(Y[EN]) - lo)
        grid(ax)
        fade(ax, n, Y[EN], VERM, lo, 0.16)
        for m in (PE, SF, PR):
            ax.plot(n, Y[m], color=C[m], ls=S[m], lw=1.35, zorder=4)
        ax.plot(n, Y[EN], color=VERM, lw=1.9, zorder=7)
        ax.set_xlim(0, 40)
        ax.set_ylim(lo, hi)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlabel('Broadcast slot')
        ax.set_ylabel('Fleet accuracy')
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(short)
        letter(ax, l, D['curves'][d]['name'], -29)
    ax = g[3]
    Q = D['quarters']
    grid(ax)
    x = np.arange(4)
    for m in (PE, SF, PR, EN):
        ax.plot(x, Q[m], color=C[m], ls=S[m], lw=1.8 if m == EN else 1.4, zorder=6)
        m == PR or point(ax, x, Q[m], M[m], C[m], 4 if m == EN else 3.4)
    ax.fill_between(x, Q[SF], Q[EN], color=VERM, alpha=0.10, lw=0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{100 * v:.0f}' for v in D['quarter_rate']])
    ax.set_xlim(-0.2, 3.2)
    ax.set_xlabel('Reception rate (%)')
    ax.set_ylabel('Mean fleet accuracy')
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(short)
    letter(ax, 'd', 'Quarters of the links', -29)
    f.legend(
        [key(m, m != PR) for m in (EN, PR, SF, PE)],
        ['ENCORE', 'coded subspace, prepared model', 'coded subspace', 'PET'],
        ncol=4,
        loc='upper right',
        bbox_to_anchor=(1.0, 1.02),
        columnspacing=1.45,
        handlelength=2.4,
        handletextpad=0.45,
        borderpad=0.1,
    )
    q = f.add_axes([39 / W / 72, 147.4 / 156, 33 / W / 72, 5 / 156])
    q.imshow(np.linspace(0, 1, 100)[None], cmap=cm, aspect='auto')
    q.axis('off')
    q.text(-0.06, 0.46, '1', ha='right', va='center', transform=q.transAxes)
    q.text(1.06, 0.46, '≥32 packets held', va='center', transform=q.transAxes)
    save(f, 'fig_fleet')


def fig_conditions():
    f, g = panels(150, [(33, 74), (142, 75), (252, 56), (344, 56), (444, 62)], 25.5, 28)

    def two(ax, x, q, l, t, xl, lg=False, dx=-29, yl='Mean fleet accuracy'):
        grid(ax)
        for m, k_ in ((SF, 'coded'), (EN, 'ENCORE')):
            ax.plot(x, q[k_], color=C[m], ls=S[m], lw=1.8 if m == EN else 1.4, zorder=6)
            point(ax, x, q[k_], M[m], C[m], 3.8 if m == EN else 3.2)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        letter(ax, l, t, dx)
        ax.margins(y=0.10)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(short)

    q = D['rate']
    two(
        g[0],
        np.array(q['x']) * 100,
        dict(ENCORE=q[EN], coded=q[SF]),
        'a',
        'Reception rate',
        'Reception rate (%)',
    )
    [g[0].plot(np.array(q['x']) * 100, q[m], color=C[m], ls=S[m], lw=1.3, zorder=5) for m in (PE, PR)]
    g[0].set_xlim(0, 103)
    g[0].set_xticks([5, 25, 50, 75, 100])
    q = D['length']
    ax = g[1]
    two(ax, q['x'], q, 'b', 'Longer broadcasts', 'Broadcast slots', yl='Final fleet accuracy')
    ax.set_xscale('log')
    ax.set_xticks([10, 20, 40, 80, 160, 400])
    ax.set_xticklabels(['10', '20', '40', '80', '160', '400'])
    ax.minorticks_off()
    u = q['prepared']
    NP = (10, 20, 40, 80, 120, 160)
    ax.plot(NP, [u[str(n)] for n in NP], color=C[PR], ls=S[PR], lw=1.3, zorder=5)
    i = q['x'].index(40)
    ax.plot(q['x'][i:], q['larger'][i:], color=WINE, lw=1.5, ls=(0, (1, 1)), zorder=7)
    point(ax, q['x'][i + 1 :], q['larger'][i + 1 :], 'D', WINE, 3)
    for ax, q, l, t, xl, lab in (
        (g[2], D['packet_size'], 'c', 'Packet size', 'Bytes per packet', D['packet_size']['x']),
        (
            g[3],
            D['network_size'],
            'd',
            'Network size',
            'Number of weights',
            [f'{v / 1000:.0f}k' for v in D['network_size']['x']],
        ),
    ):
        two(ax, range(3), q, l, t, xl)
        [
            ax.plot(range(3), v[j], color=C[m], lw=0.6, alpha=0.45, zorder=3)
            for v in q['seeds']
            for j, m in ((0, EN), (1, SF))
        ]
        ax.set_xticks(range(3))
        ax.set_xticklabels(lab)
        ax.set_xlim(-0.18, 2.18)
    g[3].plot([1, 2], np.mean(D['network_size']['prepared'], 0), color=C[PR], ls=S[PR], lw=1.3, zorder=5)
    ax = g[4]
    q = D['words']
    ns = q['x']
    grid(ax)
    x = range(len(ns))
    for m in (SF, EN, PR):
        Y = np.array(q[m])
        ax.plot(
            x, Y.mean(1), color=C[m], ls=S[m], lw={EN: 1.8, SF: 1.4, PR: 1.3}[m], zorder=5 if m == PR else 6
        )
        [ax.plot(x, Y[:, s], color=C[m], lw=0.6, alpha=0.45, zorder=3) for s in range(3)]
        if m != PR:
            point(ax, x, Y.mean(1), M[m], C[m], 3.8 if m == EN else 3.2)
    ax.set_xticks(x)
    ax.set_xticklabels(ns)
    ax.set_xlim(-0.18, len(ns) - 0.82)
    ax.set_ylim(0, None)
    ax.set_xlabel('New words')
    ax.set_ylabel('Recovered\nimprovement (%)', linespacing=1.0)
    letter(ax, 'e', 'Arriving classes', -27)
    h = [
        key(EN, True),
        key(PR),
        key(SF, True),
        key(PE),
        plt.Line2D([], [], color=WINE, lw=1.5, ls=(0, (1, 1)), marker='D', ms=3, mfc='white', mew=1.1),
    ]
    f.legend(
        h,
        ['ENCORE', 'coded subspace, prepared model', 'coded subspace', 'PET', 'ENCORE, then a larger update'],
        ncol=5,
        loc='upper right',
        bbox_to_anchor=(1.0, 1.02),
        columnspacing=1.2,
        handlelength=2.4,
        handletextpad=0.45,
        borderpad=0.1,
    )
    save(f, 'fig_conditions')


def fig_tasks():
    f, g = panels(156, [(33, 81), (149, 81), (270, 112), (424, 84)], 25.5, 29)
    for i, d in enumerate(('mhealth', 'wisdm')):
        curve(g[i], d, (DP, FH, LF, PE, SF, PR))
        letter(g[i], 'ab'[i], D['curves'][d]['name'], -26)
        g[i].set_xlabel('Packets received')
    ax = g[2]
    F_ = D['fixed']
    x = 100 * np.array(F_['rates'])
    e = np.array(F_['rows']['ENCORE']['rates'])
    grid(ax)
    ax.axhline(0, color=VERM, lw=1.8, zorder=5)
    for k_, c, ls, mk in (
        (1, '#7c8aa5', '-', 's'),
        (2, NAVY, (0, (5, 1.4)), 'D'),
        (4, JADE, (0, (4, 1.2, 1, 1.2)), '^'),
    ):
        y = 100 * (np.array(F_['rows'][f'K={k_}']['rates']) - e)
        ax.plot(x, y, color=c, lw=1.4, ls=ls, zorder=6)
        point(ax, x, y, mk, c, 3)
    ax.set_xlim(0, 103)
    ax.set_xticks([5, 25, 50, 75, 100])
    ax.set_ylim(-11.5, 3)
    ax.set_yticks([-10, -5, 0])
    ax.set_xlabel('Reception rate (%)')
    ax.set_ylabel('Change (points)')
    ax.text(58, 1.75, 'ENCORE', color=VERM, ha='center', va='center', path_effects=HALO, zorder=9)
    for t_, xy, c in (
        ('1 packet', (101, -4.4), '#5f6d88'),
        ('2 packets', (24, -3.6), NAVY),
        ('4 packets', (24, -8.0), JADE),
    ):
        ax.text(
            *xy, t_, color=c, ha='right' if xy[0] > 90 else 'left', va='center', path_effects=HALO, zorder=9
        )
    letter(ax, 'c', 'Fixed code length', -26)
    ax = g[3]
    ax.plot([0.45, 0.95], [0.45, 0.95], color=INK, lw=0.9, ls=DOT, zorder=6)
    for d, c, mk, x, y, h in (
        ('reloc', '#cf7a69', 'x', 0.47, 0.85, 'left'),
        ('kws35', VERM, '+', 0.945, 0.635, 'right'),
        ('har', WINE, '.', 0.86, 0.925, 'right'),
    ):
        ax.scatter(
            D['blocks'][d]['predicted'],
            D['blocks'][d]['decoded'],
            s=5 if mk != '.' else 7,
            color=c,
            alpha=0.5,
            lw=0.6 if mk != '.' else 0,
            marker=mk,
            zorder=4,
        )
        ax.text(x, y, TASK[d], color='#a34c3b' if d == 'reloc' else c, ha=h, va='center')
    t = [0.5, 0.6, 0.7, 0.8, 0.9]
    ax.set_xlim(0.45, 0.95)
    ax.set_ylim(0.45, 0.95)
    ax.set_xticks(t)
    ax.set_yticks(t)
    ax.set_xticklabels([f'{q:.1f}' for q in t])
    ax.set_yticklabels([f'{q:.1f}' for q in t])
    ax.set_xlabel('Predicted accuracy')
    ax.set_ylabel('Decoded accuracy')
    letter(ax, 'd', 'Loss patterns', -25)
    L = (EN, PR, SF, PE, LF, FH, DP)
    f.legend(
        [key(m) for m in L],
        [
            'ENCORE',
            'coded subspace, prepared model',
            'coded subspace',
            'PET',
            'coded low-rank factors',
            FH,
            DP,
        ],
        ncol=7,
        loc='upper left',
        bbox_to_anchor=(0.0, 1.02),
        columnspacing=0.62,
        handlelength=1.8,
        handletextpad=0.35,
        borderpad=0.1,
    )
    save(f, 'fig_tasks')


def fig_detail():
    f, g = panels(150, [(34, 118), (166, 118), (346, 120)], 25.5, 14.5)
    V = D['recall']
    m = V['added']
    n = 35 - m
    t = [0, 2, 4, 7, 11, 14]
    for i, (s, l) in enumerate((('encore', 'ENCORE'), ('coded', f"Coded subspace, {V['K']} packets"))):
        ax = g[i]
        im = ax.imshow(np.array(V[s]).T, aspect='auto', cmap=BLUE, vmin=0, vmax=1, interpolation='nearest')
        ax.axhline(n - 0.5, color=VERM, lw=1.2)
        ax.set_xticks(t)
        ax.set_xticklabels([V['k'][j] for j in t])
        ax.set_yticks([n / 2 - 0.5, n + m / 2 - 0.5])
        ax.set_yticklabels(['25 known', '10 added'] if i == 0 else ['', ''], rotation=90, va='center')
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Packets received')
        letter(ax, 'ab'[i], l, 0 if i else -10)
    a = f.add_axes([290 / W / 72, 25.5 / 150, 5 / W / 72, 110 / 150])
    cb = f.colorbar(im, cax=a)
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['0', '0.5', '1'])
    a.tick_params(pad=1.4, length=1.8)
    f.text(313 / W / 72, 80 / 150, 'Recall', rotation=90, ha='center', va='center', fontsize=LABEL)
    ax = g[2]
    im = ax.imshow(
        np.array(D['rows']).T,
        origin='lower',
        extent=(0.5, 40.5, 0.5, 40.5),
        aspect='auto',
        cmap=SEQ,
        vmin=0,
        vmax=1,
        interpolation='nearest',
    )
    q = ax.contour(
        k,
        k,
        np.array(D['rows']).T,
        levels=[0.1, 0.5, 0.9],
        colors=[NAVY, 'white', 'white'],
        linewidths=[1.1, 1.4, 1.1],
        linestyles=['--', '-', ':'],
    )
    ax.clabel(
        q,
        fmt={0.1: '0.1', 0.5: '0.5', 0.9: '0.9'},
        fontsize=TICK,
        inline_spacing=2,
        manual=[(29, 22), (31, 12), (31, 5)],
    )
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_yticks([1, 10, 20, 30, 40])
    ax.set_xlabel('Packets received')
    ax.set_ylabel('Row of the table')
    letter(ax, 'c', 'Recovered share', -25)
    a = f.add_axes([472 / W / 72, 25.5 / 150, 5 / W / 72, 110 / 150])
    cb = f.colorbar(im, cax=a)
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(['0', '0.5', '1'])
    a.tick_params(pad=1.4, length=1.8)
    f.text(496 / W / 72, 80 / 150, 'Share', rotation=90, ha='center', va='center', fontsize=LABEL)
    save(f, 'fig_detail')


FIG = dict(
    rehearsal=fig_rehearsal,
    curves=fig_curves,
    fleet=fig_fleet,
    conditions=fig_conditions,
    tasks=fig_tasks,
    detail=fig_detail,
)
if __name__ == '__main__':
    for n in sys.argv[1:] or FIG:
        FIG[n]()
        plt.close('all')
