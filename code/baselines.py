"""The compared methods. Each method fills the same 40 packets of 48 bytes and returns a function that gives
the weights of a node with the packets S.
The random-subspace updates and priority encoding (Layered) are in core.py. References are listed in
README.md.
"""

from core import *

M4 = 92  # 4-bit coefficients that fit into a packet beside its rounding step


def _train(t, P, fwd, steps, lr, kd=0.6, seed=0, E=1, lrs=None):
    """Same optimizer, schedule, and distillation loss as in a real update of ENCORE. fwd(rng) -> D x E
    weights."""
    o = torch.optim.Adam([{'params': [p], 'lr': l} for p, l in zip(P, lrs or [lr] * len(P))])
    h = torch.optim.lr_scheduler.OneCycleLR(o, lrs or [lr] * len(P), total_steps=steps)
    g = torch.Generator().manual_seed(500 + seed + t.seed)
    rng = np.random.default_rng(500 + seed + t.seed)
    for _ in range(steps):
        l = t.lossE(fwd(rng), g, 128, kd)
        o.zero_grad()
        l.backward()
        o.step()
        h.step()


def weight_changes(t):  # plain weight changes of the fully trained model, starting from the last layer
    d = t.tF - t.t0
    o = torch.arange(t.D - 1, -1, -1)[: N * PB].view(N, PB)

    def f(S):
        v = t.t0.clone()
        i = o[torch.as_tensor(S)]
        v[i.flatten()] += q8(d[i]).flatten()
        return v

    return f


def dpu(t, K=None, steps=1500):
    """Deep partial updating: retrain the weights that contribute most to the loss reduction and send 2-byte
    positions with 1-byte values.
    K: only as many weights as fit into K packets, behind an ideal erasure code."""
    d = t.tF - t.t0
    v = t.t0.clone().requires_grad_(True)
    j = torch.arange(1024)
    t.loss(v, j, 0).backward()
    imp = (v.grad * d).abs() + (d / t.scale).abs() * 1e-3
    e = PB // 3
    ix = imp.argsort(descending=True)[: (K or N) * e]
    w = d[ix].clone().requires_grad_(True)
    _train(t, [w], lambda r: t.t0.index_add(0, ix, w)[:, None], steps, 3e-3)
    w = q8(w.detach().view(-1, e))
    ix = ix.view(-1, e)
    if K:
        full = t.t0.index_add(0, ix.flatten(), w.flatten())
        return lambda S: full if len(S) >= K else t.t0

    def f(S):
        S = torch.as_tensor(S)
        return t.t0.index_add(0, ix[S].flatten(), w[S].flatten())

    return f


def lora(
    t, mode, steps=1500
):  # low-rank factors of all weight matrices, 4 bits. mode: plain | losses (trained with lost packets) | coded (rank 1 behind an ideal erasure code)
    fs = [(i, s[0], int(np.prod(s[1:]))) for i, s in enumerate(t.shapes) if len(s) > 1]
    bias = [i for i, s in enumerate(t.shapes) if len(s) == 1]
    nb = sum(t.sz[i] for i in bias)
    one = sum(a + b for _, a, b in fs)
    r = 1 if mode == 'coded' else max(1, (N * M4 - nb) // one)
    tot = one * r + nb
    K = min(N, math.ceil(tot / M4))
    n = K if mode == 'coded' else N
    g = torch.Generator().manual_seed(3 + t.seed)
    P = torch.zeros(n * M4)
    o = 0
    for _, a, b in fs:
        P[o + a * r : o + (a + b) * r] = torch.randn(b * r, generator=g) * 0.5
        o += (a + b) * r
    P = P.view(n, M4).requires_grad_(True)

    def build(q):
        q, o, dv = q.flatten(), 0, [None] * t.nT
        for i, a, b in fs:
            A, B = q[o : o + a * r].view(a, r), q[o + a * r : o + (a + b) * r].view(r, b)
            o += (a + b) * r
            dv[i] = (A @ B).flatten() * t.scale[t.off[i]] * 3
        for i in bias:
            dv[i] = q[o : o + t.sz[i]] * t.scale[t.off[i]]
            o += t.sz[i]
        return t.t0 + torch.cat(dv)

    def fwd(rng):
        if mode != 'losses':
            return build(ste(P, 4))[:, None]
        q = ste(P, 4)
        out = []
        for k in [max(1, int(math.ceil(N * u**1.5))) for u in rng.random(4)]:
            mk = torch.zeros(N, 1)
            mk[torch.tensor(rng.choice(N, k, replace=False))] = 1
            out.append(build(q * mk))
        return torch.stack(out, 1)

    _train(t, [P], fwd, steps, 0.02)
    q = q8(P.detach(), 4)
    if mode == 'coded':
        full = build(q)
        return (lambda S: full if len(S) >= K else t.t0), K

    def f(S):
        mk = torch.zeros(N, 1)
        mk[torch.as_tensor(S)] = 1
        return build(q * mk)

    return f, K


def _repeated(
    t, d, ix
):  # values d at the positions ix, in packets of 92 that are repeated until 40 packets are full
    n = math.ceil(len(ix) / M4)

    def f(S):
        v = t.t0.clone()
        for s in {int(q) % n for q in S}:
            i = ix[s * M4 : (s + 1) * M4]
            v[i] += q8(d[i], 4)
        return v

    return f


def _class_rows(t, cs):  # weights and bias of the classifier for the classes cs
    w = 8 * t.w
    return torch.tensor(
        sum((list(range(t.off[12] + c * w, t.off[12] + (c + 1) * w)) + [t.off[13] + c] for c in cs), [])
    )


def classifier(
    t, steps=1500
):  # new classifier layer on frozen features; the rows of the new classes come first
    m = torch.zeros(t.D)
    m[t.off[12] :] = 1
    d = t.fit_full(t.t0, t.Xa, t.ya, steps, torch.Generator().manual_seed(9 + t.seed), mask=m) - t.t0
    new = list(map(int, t.new))
    return _repeated(t, d, _class_rows(t, new + [c for c in range(t.NC) if c not in new]))


def classifier_new_rows(t, steps=1500):  # only the classifier rows of the new classes
    ix = _class_rows(t, list(map(int, t.new)))
    m = torch.zeros(t.D)
    m[ix] = 1
    d = t.fit_full(t.t0, t.Xa, t.ya, steps, torch.Generator().manual_seed(9 + t.seed), mask=m) - t.t0
    return _repeated(t, d, ix)


def tinytl(t, steps=1500):  # biases and normalization parameters, behind an ideal erasure code
    ix = torch.cat([torch.arange(t.off[i], t.off[i + 1]) for i, s in enumerate(t.shapes) if len(s) == 1])
    K = math.ceil(len(ix) / M4)
    c = torch.zeros(K, M4, requires_grad=True)
    sc = t.scale[ix]
    fw = lambda q: t.t0.index_add(0, ix, q.flatten()[: len(ix)] * sc)
    _train(t, [c], lambda r: fw(ste(c, 4))[:, None], steps, 0.05)
    full = fw(q8(c.detach(), 4))
    return (lambda S: full if len(S) >= K else t.t0), K


def subspace_uncoded(
    t, steps=1500
):  # 40 rows of coefficients in a random subspace, one row per packet, without protection
    B = t.basis(N, M4, 41)
    c = torch.zeros(N, M4, requires_grad=True)
    lg = torch.zeros(t.nT, requires_grad=True)
    fw = lambda q, h: t.t0 + B(q.reshape(-1, 1))[:, 0] * torch.exp(lg)[t.lid]
    _train(t, [c, lg], lambda r: fw(ste(c, 4), 0)[:, None], steps, 0.05, lrs=[0.05, 0.02])
    q = q8(c.detach(), 4)

    @torch.no_grad()
    def f(S):
        mk = torch.zeros(N, 1)
        mk[torch.as_tensor(S)] = 1
        return fw(q * mk, 1)

    return f


def eden(
    t,
):  # randomly rotated weight changes with one bit per coordinate; lost coordinates are zero, and the scale for each packet count is selected with validation data
    d = (t.tF - t.t0) / t.scale
    n2 = 1 << int(np.ceil(np.log2(t.D)))
    g = torch.Generator().manual_seed(11)
    sg = torch.randint(0, 2, (n2,), generator=g).float() * 2 - 1
    pm = torch.randperm(n2, generator=g)

    def had(x):
        h = 1
        while h < n2:
            x = x.view(-1, 2, h)
            x = torch.stack([x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]], 1).view(-1)
            h *= 2
        return x / math.sqrt(n2)

    R = had(F.pad(d, (0, n2 - t.D)) * sg)[pm]
    e = PB * 8
    best = {}

    def dec(S, al):
        r = torch.zeros(n2)
        for s in S:
            j = slice(int(s) * e, (int(s) + 1) * e)
            r[j] = torch.sign(R[j]) * R[j].abs().mean()
        y = torch.zeros(n2)
        y[pm] = r
        return t.t0 + (had(y) * sg)[: t.D] * t.scale * al

    def f(S):
        k = len(S)
        if k not in best:
            best[k] = max((1, 1.5, 2, 3, n2 / (k * e)), key=lambda al: t.acc(dec(S, al), 'v'))
        return dec(S, best[k])

    return f


def p2u(
    t, steps=1500
):  # progressive precision: 20 packets carry the high bits of a random-subspace update, each row twice, and 20 packets the remaining bits
    g_ = N // 2
    B = t.basis(g_, PB, 43)
    c = torch.zeros(g_, PB, requires_grad=True)
    lg = torch.zeros(t.nT, requires_grad=True)
    fw = lambda q: t.t0 + B(q.reshape(-1, 1))[:, 0] * torch.exp(lg)[t.lid]
    _train(t, [c, lg], lambda r: fw(ste(c))[:, None], steps, 0.05, lrs=[0.05, 0.02])
    c = q8(c.detach())
    s = c.abs().amax(-1, keepdim=True) / 7 + 1e-9
    hi = (c / s).round().clamp(-7, 7) * s
    lo = c - hi

    @torch.no_grad()
    def f(S):
        S = np.asarray(S)
        a = S[S < g_]
        h = torch.zeros(g_, 1)
        l = torch.zeros(g_, 1)
        h[torch.as_tensor(np.r_[a * 2 % g_, (a * 2 + 1) % g_]).long()] = 1
        # a row that arrives twice counts once
        l[torch.as_tensor(S[S >= g_] - g_).long()] = 1
        return fw(h * (hi + l * lo))

    return f


@torch.no_grad()
def fhdnn(
    t,
):  # class prototypes in a random high-dimensional projection of the frozen features; each packet carries some dimensions of all classes
    dp = max(1, M4 // t.NC)
    Dh = N * dp
    g = torch.Generator().manual_seed(5)
    ft = lambda X: torch.cat([t.feats(t.t0, x)[0] for x in X.split(1000)])
    h = ft(t.Xa)
    mu = h.mean(0)
    R = torch.randn(h.shape[1], Dh, generator=g)
    H = torch.sign((h - mu) @ R)
    C = torch.stack([H[t.ya == c].mean(0) for c in range(t.NC)])
    for _ in range(5):
        pr = (H @ F.normalize(C, dim=1).T).argmax(1)
        bad = pr != t.ya
        for c in range(t.NC):
            C[c] += 0.05 * (H[bad & (t.ya == c)].sum(0) - H[bad & (pr == c)].sum(0)) / 50
    C = q8(C, 4)
    Hx = {'v': torch.sign((ft(t.Xv) - mu) @ R), 't': torch.sign((ft(t.Xt) - mu) @ R)}

    def ev(S, sp):
        d = torch.cat([torch.arange(int(s) * dp, (int(s) + 1) * dp) for s in S])
        return float(
            ((Hx[sp][:, d] @ F.normalize(C[:, d], dim=1).T).argmax(1) == {'v': t.yv, 't': t.yt}[sp])
            .float()
            .mean()
        )

    return ev
