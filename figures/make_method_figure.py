"""Overview figure (Fig. 1). One unit of the canvas is one printed point. usage: python
make_method_figure.py"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import *
from scipy.ndimage import gaussian_filter

r = np.random.default_rng(4)
WP, HP = W * 72, 181.0
fig = plt.figure(figsize=(W, HP / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WP)
ax.set_ylim(0, HP)
ax.axis('off')
F8, F9 = 7.8, 9.0


def grad_bar(ax, x0, y0, w, h, c, z=3):
    ax.imshow(
        np.array([tint(c, v) for v in np.linspace(0.35, 1, 96)])[None],
        extent=(x0, x0 + w, y0, y0 + h),
        origin='lower',
        aspect='auto',
        zorder=z,
        interpolation='bilinear',
    )
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=c, lw=0.7, zorder=z + 0.1))


def panel(x, y, w, h, c, a=0.10, rad=7, z=0):
    n = 80
    g = np.linspace(a * 1.5, a * 0.45, n)[:, None]
    rgb = np.array([tint(c, v) for v in g.ravel()]).reshape(n, 1, 3)
    im = ax.imshow(
        rgb, extent=(x, x + w, y, y + h), origin='upper', aspect='auto', zorder=z, interpolation='bilinear'
    )
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f'round,pad=0,rounding_size={rad}',
        fc='none',
        ec=tint(c, 0.62),
        lw=0.9,
        zorder=z + 0.2,
    )
    ax.add_patch(p)
    im.set_clip_path(p)


def card(x, y, w, h, c=GREY, z=3, fc='white', rad=2.6, lw=0.8, sh=True, ls='-'):
    if sh:
        for d, a in ((1.6, 0.05), (0.9, 0.07)):
            ax.add_patch(
                FancyBboxPatch(
                    (x + d * 0.5, y - d),
                    w,
                    h,
                    boxstyle=f'round,pad=0,rounding_size={rad}',
                    fc=NAVY,
                    ec='none',
                    alpha=a,
                    zorder=z - 0.1,
                )
            )
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f'round,pad=0,rounding_size={rad}', fc=fc, ec=c, lw=lw, zorder=z, ls=ls
    )
    ax.add_patch(p)
    return p


import matplotlib.patheffects as pe


def txt(x, y, s, fs=F8, c=INK, ha='center', va='center', w='regular', z=20, halo=None, **k):
    t = ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)
    if halo:
        t.set_path_effects([pe.withStroke(linewidth=2.6, foreground=halo)])
    return t


def bez(p, q, c, lw=0.6, a=0.5, z=2, bend=0.5, vert=False):
    (x0, y0), (x1, y1) = p, q
    V = (
        [(x0, y0), (x0, y0 + (y1 - y0) * bend), (x1, y1 - (y1 - y0) * bend), (x1, y1)]
        if vert
        else [(x0, y0), (x0 + (x1 - x0) * bend, y0), (x1 - (x1 - x0) * bend, y1), (x1, y1)]
    )
    ax.add_patch(
        PathPatch(Path(V, [1, 4, 4, 4]), fc='none', ec=c, lw=lw, alpha=a, zorder=z, capstyle='round')
    )


def bus(
    x0, y0, yl, xl, y1, x1, c, rc=2.2, lw=0.75, a=0.85, z=2.2
):  # one line of the bus: down from a packet, left along its lane, down beside the panel edge, right into its slot
    V = [
        (x0, y0),
        (x0, min(yl + rc, y0)),
        (x0, yl),
        (x0 - rc, yl),
        (xl + rc, yl),
        (xl, yl),
        (xl, yl - rc),
        (xl, y1 + rc),
        (xl, y1),
        (xl + rc, y1),
        (x1, y1),
    ]
    ax.add_patch(
        PathPatch(
            Path(V, [1, 2, 3, 3, 2, 3, 3, 2, 3, 3, 2]),
            fc='none',
            ec=c,
            lw=lw,
            alpha=a,
            zorder=z,
            capstyle='round',
        )
    )


def arrow(p, q, c=INK, lw=1.5, rad=0.0, z=12, ls='-', hs=6.5):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle='-|>',
            mutation_scale=hs,
            lw=lw,
            color=c,
            zorder=z,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
            joinstyle='round',
            capstyle='round',
        )
    )


def heat(x, y, w, h, A, cm=DIV, z=5, ec=INK, lw=0.5, vm=None):
    vm = vm or np.abs(A).max()
    ax.imshow(
        A,
        extent=(x, x + w, y, y + h),
        cmap=cm,
        vmin=-vm if cm is DIV else 0,
        vmax=vm,
        aspect='auto',
        zorder=z,
        interpolation='nearest',
    )
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=z + 0.1))


def wave(x, y, w, h, c, k=0, lw=0.9, z=6, rev=False):
    t = np.linspace(0, 1, 90)
    s = np.sin(2 * np.pi * (2 + k % 3) * t + k) * np.exp(-(((t - 0.35) / 0.3) ** 2)) + 0.35 * np.sin(
        2 * np.pi * (7 + k) * t
    ) * np.exp(-(((t - 0.6) / 0.25) ** 2))
    s = s[::-1] if rev else s
    ax.plot(x + w * t, y + h / 2 + s * h * 0.42, color=c, lw=lw, zorder=z, solid_capstyle='round')


def net(x, y, w, h, L=(4, 6, 6, 3), c=NAVY, hot=None, z=6, s=2.0, a=0.28, lw=0.45):
    P = [[(x + w * i / (len(L) - 1), y + h * (j + 0.5) / n) for j in range(n)] for i, n in enumerate(L)]
    q = np.random.default_rng(1)
    for i, (A, B) in enumerate(zip(P, P[1:])):
        for u in A:
            for v in B:
                ho = hot is not None and q.random() < 0.45
                ax.plot(
                    [u[0], v[0]],
                    [u[1], v[1]],
                    color=hot if ho else c,
                    alpha=0.62 if ho else a,
                    lw=lw * (1.35 if ho else 1),
                    zorder=z,
                )
    for i, A in enumerate(P):
        for u in A:
            ax.add_patch(Circle(u, s, fc='white', ec=c, lw=0.8, zorder=z + 1))
            ax.add_patch(Circle(u, s * 0.48, fc=(hot or c), ec='none', zorder=z + 1.1))
    return P


def smooth(a, b, s=0.7):
    return gaussian_filter(r.normal(size=(a, b)), s)


def factors(x, y, s=1.0, z=8):  # U C V^T glyph
    heat(x, y, 5.5 * s, 21 * s, smooth(9, 2, 0.5), z=z)
    heat(x + 8 * s, y + 10.5 * s, 10.5 * s, 10.5 * s, smooth(5, 5, 0.3), SEQ, z=z, vm=1.1)
    heat(x + 21 * s, y + 15.5 * s, 21 * s, 5.5 * s, smooth(2, 9, 0.5), z=z)


# ---------- zone 1: rehearsal ----------
X1, W1, X2, W2 = 3, 174, 181.5, 72
X3 = X2 + W2 + 4.5
COL = [VERM, OCHRE, JADE, SLATE, PLUM]
panel(X1, 3, W1, HP - 6, OCHRE, 0.13)
txt(X1 + 7, HP - 11.2, 'Rehearse invented changes', F9, VERM, ha='left', w='semibold')
T0, ST = 149, 10.9
for i in range(3):
    card(X1 + 6 + i * 2.2, 125 - i * 2.6, 36, 25, SLATE, z=3 + i * 0.5)
wave(X1 + 12.4, 122, 31, 20, NAVY, 1, z=7)
txt(X1 + 27, 112.6, 'available data', F8)
for i, o in enumerate(['reverse', 'splice', 'warp', 'mix', 'rotate']):
    y, c = T0 - i * ST, COL[i]
    card(X1 + 59, y - 4.6, 33, 9.2, c, z=6, rad=4.6, fc=tint(c, 0.14), sh=False)
    txt(X1 + 75.5, y - 0.1, o, F8)
    bez((X1 + 46.5, 132), (X1 + 59, y), c, 1.0, 0.8, 4)
    for q in range(5):
        bez((X1 + 92, y), (X1 + 109, T0 - q * ST), c, 0.7, 0.5, 4)
for q in range(5):
    y = T0 - q * ST - 5
    for d in (1.8, 0):
        card(X1 + 109 + d, y + d * 0.5, 28, 9.8, GREY, z=6 - d * 0.2, sh=False, rad=2, lw=0.6)
    wave(X1 + 111, y + 0.6, 24, 8.6, COL[q], q + 2, 0.8, 7, rev=q % 2 == 0)
    e = (np.arange(1, 5) ** -0.9)[:, None]
    bez((X1 + 139, y + 5), (X1 + 146, y + 5), GREY, 0.9, 0.8, 5)
    heat(X1 + 146, y + 0.4, 21.5, 9.2, r.normal(size=(4, 9)) * e, vm=1.6, z=7)
txt(X1 + 169, HP - 21.2, 'coefficients', F8, ha='right')
txt(X1 + 7, 92.4, 'random packet loss', F8, ha='left', halo=tint(OCHRE, 0.10))
mask = np.array([[1, 0, 1, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1, 0, 1, 1]])
for a in range(3):
    for b in range(9):
        on = mask[a, b]
        ax.add_patch(
            FancyBboxPatch(
                (X1 + 8 + b * 6.9, 79.4 - a * 7.2),
                5,
                5,
                boxstyle='round,pad=0,rounding_size=1.1',
                fc=tint(VERM, 0.35 + 0.5 * r.random()) if on else 'white',
                ec=VERM if on else GREY,
                lw=0.6,
                ls='-' if on else (0, (1.6, 1.2)),
                zorder=7,
            )
        )
for q in range(5):
    bez((X1 + 157, T0 - q * ST - 4.6), (X1 + 70, 81.9 - (q % 3) * 7.2), COL[q], 0.7, 0.33, 2.5, 0.7)
card(X1 + 82, 56, 42, 33, VERM, z=6, lw=1.1)
txt(X1 + 103, 82.2, 'decoder', F8, VERM, w='semibold')
factors(X1 + 84.3, 58, 0.9)
for b in range(3):
    bez((X1 + 70, 81.9 - b * 7.2), (X1 + 82, 73), VERM, 0.9, 0.6, 5)
Pn = net(X1 + 135, 56.5, 31, 34, (4, 6, 5, 3), NAVY, VERM, s=1.8)
for u in Pn[0]:
    bez((X1 + 124, 73), (u[0] - 2, u[1]), VERM, 0.8, 0.55, 5)
card(X1 + 131, 31.5, 37, 13, NAVY, z=6, rad=6.7, fc=tint(NAVY, 0.07), sh=False)
txt(X1 + 149.5, 37.9, 'loss', F8, NAVY, w='semibold')
arrow((X1 + 145.5, 55.5), (X1 + 145.5, 45.3), NAVY, 1.2)
arrow((X1 + 134, 45), (X1 + 134.5, 56.5), PLUM, 1.2, -0.35, ls=(0, (3, 1.6)))
arrow((X1 + 130, 39.5), (X1 + 102, 55.5), VERM, 1.3, -0.28, ls=(0, (3, 1.6)))
arrow((X1 + 130, 36.8), (X1 + 30, 63), OCHRE, 1.3, -0.27, ls=(0, (3, 1.6)))
arrow((X1 + 130, 34.4), (X1 + 66, 23.5), JADE, 1.3, -0.10, ls=(0, (3, 1.6)))
gx = np.linspace(0, 1, 40)
txt(X1 + 10.5, 37.2, 'scaling $g(k)$', F8, ha='left')
for i, c in enumerate((VERM, OCHRE, JADE, SLATE)):
    ax.plot(
        X1 + 8.5 + 54 * gx,
        11 + 20 * (1 - np.exp(-gx * (5.5 - 1.2 * i))) * (1 - 0.14 * i),
        color=c,
        lw=1.3,
        zorder=7,
    )
ax.plot([X1 + 8.5, X1 + 8.5, X1 + 63], [32, 10, 10], color=INK, lw=0.7, zorder=7)
txt(X1 + 168, 17.6, 'one model, one decoder', F8, ha='right')
txt(X1 + 168, 9.4, 'for all invented changes', F8, ha='right')
txt(X1 + 149.5, 50.6, r'$\theta_0+\Delta$', F8, ha='left')

# ---------- zone 2: firmware ----------
panel(X2, 3, W2, HP - 6, SLATE, 0.17)
txt(X2 + W2 / 2, HP - 11.2, 'Firmware', F9, NAVY, w='semibold')
bx, by, bw, bh = X2 + 7.5, 9.5, 57, 152.5
mx = bx + bw / 2
for k in range(13):
    for x in (bx - 4.4, bx + bw - 0.4):
        ax.add_patch(
            Rectangle((x, by + 6.5 + k * 11.4), 4.8, 3.3, fc=tint(OCHRE, 0.75), ec=OCHRE, lw=0.5, zorder=3)
        )
card(bx, by, bw, bh, NAVY, z=4, rad=5, lw=1.3)
sep = lambda y: ax.plot([bx + 5, bx + bw - 5], [y] * 2, color=GREY, lw=0.5, zorder=6)
txt(mx, 155, r'deployed $\theta_0$', F8)
net(bx + 11, 128.5, 35, 21, (3, 5, 5, 3), NAVY, s=1.6)
sep(124.5)
txt(mx, 118.7, 'decoder', F8, VERM, w='semibold')
for i in range(3):
    y = 104.6 - i * 10.9
    heat(bx + 5, y, 3.8, 8.8, smooth(6, 2, 0.4))
    smooth(4, 4, 0.3)
    ax.add_patch(
        Rectangle((bx + 11, y + 2.4), 6.4, 6.4, fc='white', ec=GREY, lw=0.7, ls=(0, (1.8, 1.2)), zorder=5)
    )
    heat(bx + 19.6, y + 4.9, 10.8, 3.9, smooth(2, 7, 0.4))
    txt(bx + 43.3, y + 4.6, [r'$U_1,\,V_1$', r'$U_2,\,V_2$', r'$U_L,\,V_L$'][i], 7.8)
sep(79)
txt(mx, 73.2, 'random seed', F8)
bits = r.random((4, 13)) > 0.5
ax.imshow(
    np.where(bits[..., None], np.array(tint(VERM, 0.75)), np.array(tint(SLATE, 0.7))),
    extent=(bx + 6, bx + bw - 6, 54, 67.6),
    aspect='auto',
    zorder=6,
)
sep(49.8)
txt(mx, 44, 'scaling $g(k)$', F8)
for i, c in enumerate((VERM, OCHRE, JADE, SLATE)):
    ax.plot(
        bx + 7 + 43 * gx,
        15.3 + 21 * (1 - np.exp(-gx * (5.5 - 1.2 * i))) * (1 - 0.14 * i),
        color=c,
        lw=1.2,
        zorder=7,
    )
ax.plot([bx + 7, bx + 7, bx + 51], [37.8, 14.4, 14.4], color=INK, lw=0.7, zorder=7)
arrow((X1 + 168.5, 73), (bx - 3.5, 96), VERM, 1.7, -0.18, hs=7.5)
arrow((X1 + 168.5, 28), (bx - 3.5, 28), JADE, 1.7, 0, hs=7.5)

# ---------- zone 3: server encodes ----------
RX = X3
RWd = WP - 3 - RX
YE = 102
panel(RX, YE, RWd, HP - 3 - YE, JADE, 0.15)
txt(RX + 7, HP - 11.2, 'Encode the real update', F9, '#23594d', ha='left', w='semibold')
txt(WP - 9, HP - 11.4, r'$c_n=Q\,(\Sigma_j\,h_{nj}M_j)$', 8.6, ha='right')
card(RX + 7, 139, 34, 18.5, SLATE, z=5)
wave(RX + 9, 139.8, 30, 17, VERM, 3, 1.1)
txt(RX + 24, 133, 'new data', F8)
card(RX + 7, 105.5, 34, 21.8, SLATE, z=5)
net(RX + 13, 107.2, 22, 18.4, (3, 4, 3), JADE, s=1.4)
Mx, My, Mw, Mh = RX + 55, 117, 40, 41
K = 9
en = np.arange(1, K + 1) ** -0.95
heat(Mx, My, Mw, Mh, r.normal(size=(K, 12)) * en[:, None], vm=1.5, z=6)
txt(Mx + Mw / 2 - 5.5, 109.6, r'coefficients $M$', F8, halo=tint(JADE, 0.10))
arrow((RX + 42, 148), (Mx - 2, 142), INK, 1.2, -0.1)
arrow((RX + 42, 117), (Mx - 2, 127), INK, 1.2, 0.1)
yr = lambda j: My + Mh - (j + 0.5) * Mh / K
for j in range(K):
    grad_bar(ax, Mx + Mw + 2.5, yr(j) - Mh / K / 2 + 0.7, 15 * en[j] ** 0.9, Mh / K - 1.4, VERM, z=6)
txt(Mx + Mw + 10.5, 120, r'$\sigma_j^2$', 8.4)
cx, cy, Rx, Ry = RX + 157, 131, 24, 23.5
cv = lambda t: (cx + Rx * np.cos(t) + 2.6 * np.cos(2 * t + 0.5), cy + Ry * np.sin(t) + 1.6 * np.sin(3 * t))
th = np.linspace(0, 2 * np.pi, 400)
for q, a in ((7, 0.06), (4, 0.12)):
    ax.plot(*cv(th), color=JADE, lw=q, alpha=a, zorder=5)
ax.plot(*cv(th), color=JADE, lw=1.1, zorder=6)
NB = 18
bead = [cv(t) for t in 2 * np.pi * np.arange(NB) / NB]
cmb = LSC.from_list('b', [VERM, OCHRE, JADE, SLATE, PLUM, VERM])
bc = [cmb(i / NB) for i in range(NB)]
for j in range(K - 2):
    for i in range(0, NB, 2):
        bez(
            (Mx + Mw + 3 + 15 * en[j] ** 0.9, yr(j)),
            bead[(i + j) % NB],
            VERM,
            0.55 * en[j] ** 0.5 + 0.15,
            0.36 * en[j] ** 0.4,
            3,
        )
for b, c in zip(bead, bc):
    ax.add_patch(Circle(b, 2.7, fc=c, ec='white', lw=0.8, zorder=9))
pk = [(RX + 199 + (i % 6) * 8.6, 143 - (i // 6) * 12) for i in range(NB)]
for i, (p, c) in enumerate(zip(pk, bc)):
    bez(bead[i], (p[0], p[1] + 4.5), c, 0.8, 0.45, 4)
    card(p[0], p[1], 6.8, 9.4, c, z=8, rad=1.3, fc=tint(c, 0.30), sh=False, lw=0.8)
    [
        ax.plot([p[0] + 1.4, p[0] + 5.4], [p[1] + 2.3 + 2.4 * q] * 2, color=c, lw=0.7, zorder=8.5)
        for q in range(3)
    ]
txt(RX + 223.6, 158.6, '40 packets', F8)

# ---------- channel band ----------
yB = 91.6
px = np.linspace(RX + 90, WP - 8.5, NB)
lost = {1, 3, 4, 6, 8, 9, 10, 12, 14, 15, 17}
gx0 = RX + 9
ax.plot([gx0 - 3.6, gx0, gx0 + 3.6], [yB - 4.4, yB + 4.6, yB - 4.4], color=NAVY, lw=1.1, zorder=9)
ax.plot([gx0 - 2.2, gx0 + 2.2], [yB - 1.2] * 2, color=NAVY, lw=0.9, zorder=9)
ax.add_patch(Circle((gx0, yB + 5.1), 1.5, fc=VERM, ec='none', zorder=10))
for q in (4.2, 6.8):
    ax.add_patch(
        mpl.patches.Arc((gx0, yB + 5.1), 2 * q, 2 * q, theta1=-38, theta2=38, color=VERM, lw=0.9, zorder=9)
    )
    ax.add_patch(
        mpl.patches.Arc((gx0, yB + 5.1), 2 * q, 2 * q, theta1=142, theta2=218, color=VERM, lw=0.9, zorder=9)
    )
txt(gx0 + 10, yB, 'lossy broadcast', F8, ha='left', halo='white')
for i in range(NB):
    bez((pk[i][0] + 3.4, pk[i][1]), (px[i], yB + 5.5), bc[i], 0.8, 0.42, 1.5, 0.5, True)
for i in range(NB):
    c = bc[i]
    L = i in lost
    card(
        px[i] - 3.6,
        yB - 5.2,
        7.2,
        10.6,
        GREY if L else c,
        z=8,
        rad=1.5,
        fc='white' if L else tint(c, 0.32),
        sh=not L,
        lw=0.8,
        ls=(0, (1.6, 1.2)) if L else '-',
    )
    if L:
        [
            ax.plot([px[i] - 1.8, px[i] + 1.8], [yB - 1.8 * q, yB + 1.8 * q], color=GREY, lw=0.8, zorder=9)
            for q in (1, -1)
        ]
    else:
        [
            ax.plot([px[i] - 2, px[i] + 2], [yB - 2.3 + 2.4 * q] * 2, color=c, lw=0.7, zorder=9)
            for q in range(3)
        ]

# ---------- zone 4: node ----------
panel(RX, 3, RWd, 75, VERM, 0.11)
txt(RX + 8.5, 69.6, 'Rebuild from any received packets', F9, VERM, ha='left', w='semibold')
rec = [i for i in range(NB) if i not in lost]
sx = RX + 9
# first packet at the bottom, so that no two lines of the bus cross
ys = [15.6 + q * 6.9 for q in range(len(rec))]
for q, i in enumerate(rec):
    y, c = ys[q], bc[i]
    card(sx, y, 18.4, 5.8, c, z=8, rad=1.4, fc=tint(c, 0.3), sh=False, lw=0.8)
    [ax.plot([sx + 2 + 2.9 * u] * 2, [y + 1.4, y + 4.4], color=c, lw=0.8, zorder=9) for u in range(6)]
    bus(px[i], yB - 5.2, 85.1 - 0.92 * q, RX + 1.3 + 0.92 * q, y + 2.9, sx, c)
ex, ew = RX + 42, 51
card(ex, 16.5, ew, 45.5, NAVY, z=7, lw=1.1)
txt(ex + ew / 2, 55.4, 'linear solve', 7.7, NAVY, w='semibold')
heat(ex + 5, 21.5, 25, 27, np.abs(np.eye(7)) * 1.2 + np.abs(smooth(7, 7, 0.3)) * 0.8, BLUE, z=9, vm=1.6)
txt(ex + 40.5, 35, r'$k\times k$', 8.4)
for q in range(len(rec)):
    bez((sx + 18.4, ys[q] + 2.9), (ex, 39.2 + (q - 3) * 3.4), bc[rec[q]], 1.0, 0.7, 6)
hx = RX + 105
Yh, Hh = 16.5, 45.5
heat(hx, Yh, 23, Hh, r.normal(size=(K, 7)) * en[:, None], vm=1.5, z=8)
txt(hx + 11.5, 9.6, r'$\hat{M}$', 8.8)
for q in range(6):
    bez((ex + ew, 25.5 + q * 5.4), (hx, Yh + 4 + q * 7.5), NAVY, 0.8, 0.45, 5)
zx = RX + 149
nz = 16
for j in range(K):
    for u in range(3):
        b = r.integers(nz)
        bez(
            (hx + 23, Yh + Hh - (j + 0.5) * Hh / K),
            (zx, Yh + Hh - (b + 0.5) * Hh / nz),
            VERM if r.random() > 0.5 else NAVY,
            0.6,
            0.42,
            4,
        )
for b in range(nz):
    ax.add_patch(
        Rectangle(
            (zx, Yh + Hh - (b + 1) * Hh / nz + 0.25),
            6.5,
            Hh / nz - 0.5,
            fc=tint(OCHRE, 0.25 + 0.75 * r.random()),
            ec=OCHRE,
            lw=0.3,
            zorder=8,
        )
    )
txt(zx + 1, 9.4, 'expansion', F8)
dx = RX + 168
card(dx, 16.5, 37, 45.5, VERM, z=7, lw=1.1)
txt(dx + 18.5, 55.4, 'decoder', F8, VERM, w='semibold')
factors(dx + 3.2, 31.5, 0.74, 9)
txt(dx + 18.5, 23.6, r'$U_l\,C_l V_l^{\top}$', 8.4)
for b in range(0, nz, 2):
    bez((zx + 6.5, Yh + Hh - (b + 0.5) * Hh / nz), (dx, 39.2 + (3.5 - b / 2) * 3.6), OCHRE, 0.8, 0.6, 6)
nx = RX + 216
net(nx, 16.5, 30, 45.5, (4, 6, 5), NAVY, VERM, s=1.9)
txt(nx + 15, 9.4, r'$\theta_0+\Delta(S)$', F8)
for u in range(4):
    bez((dx + 37, 39.2), (nx - 2, 22.2 + 11.4 * u), VERM, 0.9, 0.6, 6)
arrow((bx + bw + 4.6, 136), (RX + 5.5, 136), NAVY, 1.7, 0, hs=7.5)
arrow((bx + bw + 4.6, 9.4), (RX + 13, 9.4), NAVY, 1.7, 0, hs=7.5)
txt(RX + 15.5, 9.4, 'from the firmware', F8, ha='left')
save(fig, 'fig_method')
