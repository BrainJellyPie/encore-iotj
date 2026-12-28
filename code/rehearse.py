"""ENCORE. Before deployment, the server invents changes from the data that it already has and trains the
deployed model together with a linear update
decoder, which expands a few coefficients into a change of all weights. Both are written into the firmware,
and a real update sends only a coefficient table.
"""

import copy
from core import *

# columns of U_l and V_l for the convolutions, columns of V_l for the classifier
RO, RI, RH = 24, 32, 48


class PseudoTasks:
    """T invented changes made from the data available before deployment. Added classes: reversed, spliced,
    warped, and mixed recordings act as classes that
    do not exist yet. Moved sensor (no added class): the same classes seen by a randomly rotated, scaled,
    and filtered sensor.
    """

    def __init__(self, t, T=16, seed=0):
        self.t, self.T = t, T
        r = np.random.default_rng(3000 + t.seed + 17 * seed)
        new = list(map(int, t.new))
        self.new, self.rng, self.X, self.y = new, r, t.X0, t.y0
        self.spec = t.X0.shape[1] >= 12
        old = sorted(set(self.y.tolist()))
        self.by = {c: torch.where(self.y == c)[0] for c in old}
        self.fr = len(new) / t.NC
        self.defs = (
            [
                [
                    (int(r.integers(0, 4)), int(a), int(r.choice([q for q in old if q != a])))
                    for a in r.choice(old, len(new), replace=len(new) > len(old))
                ]
                for _ in range(T)
            ]
            if new
            else [self._mount() for _ in range(T)]
        )

    def _mount(self):
        r = self.rng
        C = self.X.shape[1]
        R = np.zeros((C, C), np.float32)
        for o in range(0, C, 3):
            q = np.linalg.qr(r.normal(size=(3, 3)))[0]
            R[o : o + 3, o : o + 3] = q * r.uniform(0.6, 1.6, 3)[:, None]
        f = r.normal(size=5) * 0.35
        f[2] += 1
        return torch.tensor(R), torch.tensor(f / np.abs(f).sum() * 1.2, dtype=torch.float32)

    def sensor(self, tau):  # the classes stay the same, so the deployed model can be judged without an update
        return not self.new

    def pick(self, c):
        i = self.by[c]
        return self.X[i[int(self.rng.integers(len(i)))]]

    def batch(self, tau, b, g):
        r = self.rng
        L = self.X.shape[2]
        if not self.new:
            j = torch.randint(len(self.X), (b,), generator=g)
            R, f = self.defs[tau]
            x = torch.einsum('ij,bjl->bil', R, self.X[j])
            return F.conv1d(x.flatten(0, 1)[:, None], f[None, None], padding=2)[:, 0].view_as(x), self.y[j]
        nn = int(r.binomial(b, self.fr))
        j = torch.randint(len(self.X), (b - nn,), generator=g)
        X, y = [self.X[j]], [self.y[j]]
        for q in r.integers(0, len(self.new), nn):
            ty, a, c = self.defs[tau][q]
            xa = self.pick(a)
            # reversed, spliced, warped or shifted in frequency, mixed
            if ty == 0:
                x = xa.flip(1)
            elif ty == 1:
                x = torch.cat([xa[:, : L // 2], self.pick(c)[:, L // 2 :]], 1)
            elif ty == 2:
                x = (
                    torch.roll(xa, 5, 0)
                    if self.spec
                    else F.interpolate(xa[None, :, : int(L / 1.5)], size=L, mode='linear')[0] * 1.3
                )
            else:
                x = torch.maximum(xa, self.pick(c)) if self.spec else (xa + self.pick(c)) * 0.7
            X.append(x[None])
            y.append(torch.tensor([self.new[q]]))
        return torch.cat(X), torch.cat(y)


class OtherKind(PseudoTasks):
    """Invented changes of the other kind: added classes for a task whose sensor moves, and moved sensors
    for a task whose classes are added."""

    def __init__(self, t, T=64):
        new = t.new
        t.new = [] if len(new) else list(range(t.NC))
        PseudoTasks.__init__(self, t, T)
        t.new = new
        if not len(new):
            self.fr = 0.5


class BothKinds:
    """Half of the invented changes of each kind, one decoder for both."""

    def __init__(self, t, T=64):
        self.a, self.b, self.T = PseudoTasks(t, T // 2), OtherKind(t, T // 2), T
        self.spec = self.a.spec

    def sensor(self, tau):
        h = self.T // 2
        return self.a.sensor(tau) if tau < h else self.b.sensor(tau - h)

    def batch(self, tau, b, g):
        h = self.T // 2
        return self.a.batch(tau, b, g) if tau < h else self.b.batch(tau - h, b, g)


class Decoder:
    """Update decoder: d coordinates z (here Dz) -> change of all D weights. Convolution l: U_l C_l V_l^T.
    Classifier: C V^T. Biases and normalization: direct."""

    def __init__(self, t, learn=True, seed=0):
        self.t = t
        g = torch.Generator().manual_seed(seed + 11)
        self.U, self.V, self.sl, o = {}, {}, [], 0
        with torch.no_grad():
            acts = self._acts(t.X0[:2048])
        for i, sh in enumerate(t.shapes):
            if len(sh) == 1:
                n = sh[0]
                self.sl.append((o, o + n, None))
                o += n
                continue
            out, inn = sh[0], int(np.prod(sh[1:]))
            ri = min(inn, RI if i < 12 else RH)
            ro = min(out, RO) if i < 12 else out
            A = acts[i]
            w, Q = torch.linalg.eigh(A.T @ A / len(A))
            Q = Q[:, -ri:].flip(1)
            w = w[-ri:].flip(0)
            self.V[i] = (Q / (w + w.mean() * 0.1).sqrt()).clone()
            self.V[i] *= math.sqrt(ri) / self.V[i].norm() * math.sqrt(inn) / math.sqrt(ri)
            if i < 12:
                self.U[i] = torch.linalg.qr(torch.randn(out, out, generator=g))[0][:, :ro].clone()
            self.sl.append((o, o + ro * ri, (ro, ri)))
            o += ro * ri
        self.Dz = o
        self.gid = torch.cat([torch.full((b - a,), i) for i, (a, b, _) in enumerate(self.sl)])
        sc = torch.zeros(o)
        for i, (a, b, q) in enumerate(self.sl):
            sc[a:b] = float(t.scale[t.off[i]]) * (
                1
                if q is None
                else math.sqrt(t.sz[i] / (b - a))
                / (self.V[i].norm() / math.sqrt(self.V[i].shape[1]))
                * math.sqrt(1.0)
            )
        self.ls = sc.log()
        self.P = list(self.U.values()) + list(self.V.values()) + [self.ls]
        [p.requires_grad_(learn) for p in self.P]
        self.flash = sum(p.numel() for p in self.P)

    def _acts(self, x):  # inputs of the weight matrices in the deployed model
        t = self.t
        p = [t.t0[t.off[i] : t.off[i + 1]].view(t.shapes[i]) for i in range(t.nT)]
        A = {}
        un = (
            lambda x, k, st, pd: F.unfold(x[:, :, None], (1, k), stride=(1, st), padding=(0, pd))
            .transpose(1, 2)
            .flatten(0, 1)
        )
        sub = lambda a: a[torch.randperm(len(a), generator=torch.Generator().manual_seed(1))[:6000]]
        A[0] = sub(un(x, t.k0, t.s0, t.k0 // 2))
        x = F.relu(F.group_norm(F.conv1d(x, p[0], p[1], t.s0, t.k0 // 2), 4, p[2], p[3]))
        A[4] = sub(un(x, 5, 2, 2))
        x = F.relu(F.group_norm(F.conv1d(x, p[4], p[5], 2, 2), 4, p[6], p[7]))
        A[8] = sub(un(x, 5, 2, 2))
        x = F.relu(F.group_norm(F.conv1d(x, p[8], p[9], 2, 2), 4, p[10], p[11]))
        A[12] = F.adaptive_avg_pool1d(x, 4).flatten(1)
        return A

    def __call__(self, Z):  # Dz x E -> D x E
        E = Z.shape[1]
        Z = Z * self.ls.exp()[:, None]
        out = []
        for i, (a, b, q) in enumerate(self.sl):
            z = Z[a:b]
            if q is None:
                out.append(z)
                continue
            C = z.reshape(q[0], q[1], E).permute(2, 0, 1)
            W = C @ self.V[i].T
            if i in self.U:
                W = self.U[i] @ W
            out.append(W.flatten(1).T)
        return torch.cat(out)

    def freeze(self):
        [p.requires_grad_(False) for p in self.P]
        return self


class ZSketch(
    Sketch
):  # the same random assignment, from the coefficient table to the coordinates of the decoder
    def __init__(self, D, K, m, sd):
        class _:
            pass

        q = _()
        q.D, q.seed, q.scale = D, 0, torch.ones(D) / 8.0
        super().__init__(q, K, m, sd)


class Code:
    """Packets for the coefficient table of the decoder, the same in rehearsal and in a real update. Packet
    n carries c_n = Q(sum_j sig_j h_nj M_j).
    A node estimates the rows by linear minimum mean-square error estimation over the received packets. The
    decoder and the scaling factors, which depend
    on the number of packets, are learned in rehearsal and stay in the firmware. mixed=False: each packet
    carries one row (variant of the packet design).
    """

    def __init__(self, dec, K=N, m=92, bits=4, alpha=3.0, seed=5, mixed=True):
        self.dec, self.K, self.m, self.bits, self.mixed = dec, K, m, bits, mixed
        self.B = ZSketch(dec.Dz, K, m, seed)
        L = 2 ** (bits - 1) - 1
        self.lam = (2.7 / L) ** 2 / 12
        self.H = frame(N, K, seed) if mixed else torch.eye(N)
        self.ls = (-alpha / 2) * torch.arange(1, K + 1).float().log() if mixed else torch.zeros(K)
        self.lg = torch.zeros(3, dec.t.nT)

    def sig(self):
        v = self.ls.exp()
        return v / v.pow(2).sum().sqrt()

    def packets(self, M, hard=False):
        c = (self.H * self.sig()) @ M if self.mixed else M
        return q8(c, self.bits) if hard else ste(c, self.bits)

    def rows(self, C, S):  # estimate of the coefficient table from the packets S
        if not self.mixed:
            return torch.zeros(self.K, self.m).index_add(0, S, C[S])
        with torch.no_grad():
            A = (self.H[S] * self.sig()).double()
            R = (A.T @ torch.linalg.inv(A @ A.T + self.lam * torch.eye(len(S), dtype=torch.double))).float()
        # a row enters the update with the weight that it has in the packets
        return (R @ C[S]) * torch.exp(self.ls - self.ls[0])[:, None]

    def update(self, Cs, Ss, lg=None):  # one weight update for each pair of packets and received set
        lg = self.lg if lg is None else lg
        U = torch.stack([self.rows(C, S).flatten() for C, S in zip(Cs, Ss)], 1)
        r = torch.tensor([math.log(len(S) / N) for S in Ss])
        return self.dec(
            self.B(U) * torch.exp(lg[0][:, None] + lg[1][:, None] * r + lg[2][:, None] * r * r)[self.dec.gid]
        )

    def state(self):
        return dict(th=self.th, P=[p.detach().clone() for p in self.dec.P], lg=self.lg.detach().clone())

    def load(self, o):
        with torch.no_grad():
            [p.copy_(q) for p, q in zip(self.dec.P, o['P'])]
        self.lg, self.th = o['lg'], o['th']
        self.dec.freeze()
        return self


def counts(rng, E, n=N, pw=1.5):
    return [max(1, int(math.ceil(n * q**pw))) for q in (np.arange(E) + rng.random(E)) / E]


def rehearse(
    t,
    code,
    tasks,
    steps=10000,
    E=8,
    bs=128,
    lr=0.05,
    lrs=0.02,
    lrp=3e-3,
    lrm=1e-3,
    seed=0,
    losses=True,
    model=True,
    keep=0.7,
    l0=True,
):
    """Joint training of the deployed model, the decoder, the scaling factors, and one coefficient table for
    each invented change. Each step draws E invented
    changes and one random packet set for each. losses=False: all packets arrive in rehearsal. model=False:
    the deployed model stays the conventionally
    trained one. keep: share of the distillation loss that protects the original task. l0=False: without the
    term for nodes that hold no packet.
    """
    # input noise only for log spectrograms, because it would hide the quiet classes of raw signals
    noise = 0.3 if tasks.spec else 0.0
    dec = code.dec
    M = torch.zeros(tasks.T, code.K, code.m, requires_grad=True)
    lg = torch.zeros(3, t.nT, requires_grad=True)
    code.lg = lg
    th = t.t0.clone().requires_grad_(model)
    gp = [{'params': [M], 'lr': lr}, {'params': [lg], 'lr': lrs}, {'params': dec.P, 'lr': lrp}] + (
        [{'params': [th], 'lr': lrm}] if model else []
    )
    o = torch.optim.Adam(gp)
    h = torch.optim.lr_scheduler.OneCycleLR(o, [q['lr'] for q in gp], total_steps=steps)
    g = torch.Generator().manual_seed(seed + t.seed)
    rng = np.random.default_rng(seed + t.seed)
    for i in range(steps):
        ta = rng.choice(tasks.T, E, replace=tasks.T < E)
        Ss = [torch.tensor(rng.choice(N, k, replace=False)) for k in (counts(rng, E) if losses else [N] * E)]
        V = th[:, None] + code.update([code.packets(M[a]) for a in ta], Ss)
        B = [tasks.batch(a, bs // E, g) for a in ta]
        X = torch.stack([b[0] for b in B])
        l = F.cross_entropy(
            t.fwdE(V, X + noise * torch.randn(X.shape, generator=g) if noise else X).flatten(0, 1),
            torch.cat([b[1] for b in B]),
        )
        if model:  # the deployed model keeps its original task
            j = torch.randint(len(t.X0), (bs // 2,), generator=g)
            x = t.X0[j]
            z = t.fwd(th, x + noise * torch.randn(x.shape, generator=g) if noise else x)
            l = (
                l
                + (1 - keep) * F.cross_entropy(z, t.y0[j])
                + keep
                * 4
                * F.kl_div(
                    F.log_softmax(z / 2, 1), F.softmax(t.fwd(t.t0, x).detach() / 2, 1), reduction='batchmean'
                )
            )
        z0 = [i for i, a in enumerate(ta) if tasks.sensor(int(a))] if l0 and model else []
        if z0:  # nodes without any packet use the deployed model
            l = l + F.cross_entropy(t.fwd(th, X[z0].flatten(0, 1)), torch.cat([B[i][1] for i in z0]))
        o.zero_grad()
        l.backward()
        o.step()
        h.step()
    code.lg, code.th = lg.detach().clone(), th.detach().clone()
    dec.freeze()
    return code


def rehearsed_task(t, th):
    """The same task with th as the deployed model."""
    q = copy.copy(t)
    q.t0 = th
    q.b_v, q.b_t = q.acc(th, 'v'), q.acc(th, 't')
    return q


class Encore:
    """A real update. Only the coefficient table is fitted, while the decoder, the assignment, and the
    scaling factors are those in the firmware.
    free_gain: the scaling factors are fitted to the real update as well (decoders without rehearsal)."""

    def __init__(self, t, code, free_gain=False):
        self.t, self.code = t, code
        self.M = torch.zeros(code.K, code.m, requires_grad=True)
        self.lg = code.lg.clone().requires_grad_(free_gain)

    def fit(self, steps=1500, lr=0.05, kd=0.6, seed=0, E=8, bs=128, lrg=0.01):
        t = self.t
        ps = [{'params': [self.M], 'lr': lr}] + (
            [{'params': [self.lg], 'lr': lrg}] if self.lg.requires_grad else []
        )
        o = torch.optim.Adam(ps)
        h = torch.optim.lr_scheduler.OneCycleLR(o, [p['lr'] for p in ps], total_steps=steps)
        g = torch.Generator().manual_seed(500 + seed + t.seed)
        rng = np.random.default_rng(500 + seed + t.seed)
        for i in range(steps):
            Ss = [torch.tensor(rng.choice(N, k, replace=False)) for k in counts(rng, E)]
            C = self.code.packets(self.M)
            l = t.lossE(t.t0[:, None] + self.code.update([C] * E, Ss, self.lg), g, bs, kd)
            o.zero_grad()
            l.backward()
            o.step()
            h.step()
        with torch.no_grad():
            self.C = self.code.packets(self.M, True)
        return self

    @torch.no_grad()
    def dec(self, S):
        return self.t.t0 + self.code.update([self.C], [torch.as_tensor(np.asarray(S))], self.lg)[:, 0]


class RehearsedLayered:
    """The rehearsed update behind an ideal erasure code instead of the packets of ENCORE."""

    def __init__(self, t, code, levels, bits=4):
        self.t, self.code, self.lv, self.bits = t, code, levels, bits
        self.B = [ZSketch(code.dec.Dz, K, m, 5 + 31 * i) for i, (K, m) in enumerate(levels)]
        self.M = [torch.zeros(K, m, requires_grad=True) for K, m in levels]
        self.lg = code.lg.clone().requires_grad_(True)

    def weights(self, k, hard=False):
        d = 0.0
        for (K, m), B, M in zip(self.lv, self.B, self.M):
            if k >= K:
                d = d + B((q8(M.detach(), self.bits) if hard else ste(M, self.bits)).reshape(-1, 1))
        if isinstance(d, float):
            return self.t.t0
        r = math.log(max(K for K, _ in self.lv if K <= k) / N)
        return (
            self.t.t0
            + self.code.dec(
                d * torch.exp(self.lg[0] + self.lg[1] * r + self.lg[2] * r * r)[self.code.dec.gid][:, None]
            )[:, 0]
        )

    fit, weightsK = Layered.fit, Layered.weightsK

    def lift(self, U, G):
        return self.code.dec(U * G[self.code.dec.gid])

    @torch.no_grad()
    def dec(self, S):
        return self.weights(len(S), True)
