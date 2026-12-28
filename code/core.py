"""Shared parts: sensing tasks, the small 1-D CNN as a function of one flat weight vector, seeded random
subspaces, packet codes, training, and evaluation.

The folder with the prepared arrays is HOLO_DATA (default: data/ in the root of the repository), and
HOLO_THREADS sets the number of threads (default: 1).
"""

import numpy as np, torch, torch.nn.functional as F, os, math

torch.set_num_threads(int(os.environ.get('HOLO_THREADS', 1)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA = os.path.join(os.environ.get('HOLO_DATA', os.path.join(ROOT, 'data')), '')
CACHE = DATA + 'models/'
os.makedirs(CACHE, exist_ok=True)
FRONT = {
    'mhealth': (7, 2),
    'wisdm': (7, 2),
    'har': (7, 2),
    'kws35': (7, 2),
    'insect': (5, 1),
    'bearing': (64, 8),
    'reloc': (7, 2),
}
# packets of a broadcast, bytes of a packet, bytes of its rounding step
N, PAY, HDR = 40, 48, 2
PB = PAY - HDR  # int8 coefficients per packet
# packet counts at which the accuracy is measured
KS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40]


def save(o, f):  # several processes may need the same file
    torch.save(o, f'{f}.{os.getpid()}')
    os.replace(f'{f}.{os.getpid()}', f)


class Task:
    """One sensing task with one random seed: data splits, the conventionally trained model t0, and the
    fully trained model tF.
    The server has the training data, a node has only the deployed weights. w: filters of the first layer;
    steps: training steps of the two models.
    """

    def __init__(self, ds, seed, w=24, steps=None):
        steps = steps or ((4000, 5000) if ds == 'kws35' else (2000, 2500))
        self.ds, self.seed, self.w = ds, seed, w
        z = np.load(DATA + f'arrays/{ds}.npz')
        T = lambda k: torch.tensor(z[k])
        # a0, b0: data before deployment; a, b: labeled data after the change; c, d: test data after
        # the change
        a0, b0, a, b, c, d = (
            T('a0').float(),
            T('b0').long(),
            T('a').float(),
            T('b').long(),
            T('c').float(),
            T('d').long(),
        )
        self.new, self.names = z['new'], z['names']
        g = torch.Generator().manual_seed(1000 + seed)
        self.CI, self.NC = a.shape[1], int(max(b.max(), b0.max())) + 1
        self.k0, self.s0 = FRONT[ds]
        p = torch.randperm(len(a), generator=g)
        nv = min(len(p) // 8, 1500)
        va, tr = p[:nv], p[nv:]
        if len(z['va']):  # validation set fixed by the task (an unseen motor load)
            q = torch.zeros(len(a), dtype=torch.bool)
            q[T('va')] = True
            va, tr = p[q[p]][:1500], p[~q[p]]
        self.Xv, self.yv, self.Xa, self.ya, self.Xt_all, self.yt_all = a[va], b[va], a[tr], b[tr], c, d
        q = torch.randperm(len(c), generator=torch.Generator().manual_seed(7))[:2000]
        self.Xt, self.yt = c[q], d[q]
        if len(self.new):
            m = ~torch.isin(self.ya, torch.tensor(self.new))
            X0, y0 = self.Xa[m], self.ya[m]
        else:
            X0, y0 = a0, b0
        self.X0, self.y0 = X0, y0
        self.shapes = [
            (w, self.CI, self.k0),
            (w,),
            (w,),
            (w,),
            (2 * w, w, 5),
            (2 * w,),
            (2 * w,),
            (2 * w,),
            (2 * w, 2 * w, 5),
            (2 * w,),
            (2 * w,),
            (2 * w,),
            (self.NC, 8 * w),
            (self.NC,),
        ]
        self.sz = [int(np.prod(q)) for q in self.shapes]
        self.off = np.r_[0, np.cumsum(self.sz)]
        self.D = int(self.off[-1])
        self.nT = len(self.sz)
        self.lid = torch.cat([torch.full((n,), i) for i, n in enumerate(self.sz)])
        f = CACHE + f'{ds}_{seed}_{w}.pt'
        if os.path.exists(f):
            o = torch.load(f, weights_only=True)
        else:
            torch.manual_seed(seed)
            v = torch.cat([self._init(q) for q in self.shapes])
            t0 = self.fit_full(v, X0, y0, steps[0], g)
            tF = self.fit_full(t0, self.Xa, self.ya, steps[1], g)
            o = dict(t0=t0, tF=tF)
            save(o, f)
        self.t0, self.tF = o['t0'], o['tF']
        # spread of each weight tensor, which a node can compute from its own weights
        self.scale = torch.cat(
            [
                torch.full((n,), float(self.t0[self.off[i] : self.off[i + 1]].std()) + 1e-2)
                for i, n in enumerate(self.sz)
            ]
        )
        with torch.no_grad():
            self.Ta = torch.cat([self.fwd(self.tF, x) for x in self.Xa.split(512)])
        self.b_v, self.b_t, self.f_v, self.f_t = (
            self.acc(self.t0, 'v'),
            self.acc(self.t0, 't'),
            self.acc(self.tF, 'v'),
            self.acc(self.tF, 't'),
        )
        self.n_full = math.ceil(self.D / PB)

    def _init(self, q):
        if len(q) == 1:
            return torch.ones(q) if q[0] != self.NC and self._gw() else torch.zeros(q)
        fan = int(np.prod(q[1:]))
        return (torch.rand(q) * 2 - 1).flatten() / math.sqrt(fan)

    _c = 0

    def _gw(self):  # order: conv bias (0), norm weight (1), norm bias (0)
        self._c += 1
        return self._c % 3 == 2

    def feats(self, v, x):
        p = [v[self.off[i] : self.off[i + 1]].view(self.shapes[i]) for i in range(self.nT)]
        x = F.relu(F.group_norm(F.conv1d(x, p[0], p[1], self.s0, self.k0 // 2), 4, p[2], p[3]))
        x = F.relu(F.group_norm(F.conv1d(x, p[4], p[5], 2, 2), 4, p[6], p[7]))
        x = F.relu(F.group_norm(F.conv1d(x, p[8], p[9], 2, 2), 4, p[10], p[11]))
        return F.adaptive_avg_pool1d(x, 4).flatten(1), p

    def fwd(self, v, x):
        h, p = self.feats(v, x)
        return F.linear(h, p[12], p[13])

    def fwdE(
        self, V, x
    ):  # E networks at once; V: D x E weight vectors, x: E x b x channels x length  ->  E x b x classes
        E, b = V.shape[1], x.shape[1]
        p = [V[self.off[i] : self.off[i + 1]].T.reshape((E,) + self.shapes[i]) for i in range(self.nT)]
        c = lambda q: q.reshape((-1,) + q.shape[2:])
        x = x.transpose(0, 1).reshape((b, -1) + x.shape[3:])
        x = F.relu(
            F.group_norm(
                F.conv1d(x, c(p[0]), c(p[1]), self.s0, self.k0 // 2, groups=E), 4 * E, c(p[2]), c(p[3])
            )
        )
        x = F.relu(F.group_norm(F.conv1d(x, c(p[4]), c(p[5]), 2, 2, groups=E), 4 * E, c(p[6]), c(p[7])))
        x = F.relu(F.group_norm(F.conv1d(x, c(p[8]), c(p[9]), 2, 2, groups=E), 4 * E, c(p[10]), c(p[11])))
        h = F.adaptive_avg_pool1d(x, 4).view(b, E, -1).transpose(0, 1)
        return torch.baddbmm(p[13][:, None], h, p[12].transpose(1, 2))

    def lossE(self, V, g, bs=128, kd=0.6):
        E = V.shape[1]
        j = torch.randint(len(self.Xa), (E, bs // E), generator=g)
        z = self.fwdE(V, self.Xa[j]).flatten(0, 1)
        j = j.flatten()
        l = F.cross_entropy(z, self.ya[j])
        return (
            l
            if not kd
            else (1 - kd) * l
            + kd * 4 * F.kl_div(F.log_softmax(z / 2, 1), F.softmax(self.Ta[j] / 2, 1), reduction='batchmean')
        )

    def fit_full(self, v, X, y, steps, g, lr=3e-3, mask=None):
        v = v.clone().requires_grad_(True)
        o = torch.optim.AdamW([v], lr=lr, weight_decay=1e-3)
        h = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps)
        for _ in range(steps):
            j = torch.randint(len(X), (128,), generator=g)
            l = F.cross_entropy(self.fwd(v, X[j]), y[j])
            o.zero_grad()
            l.backward()
            if mask is not None:
                v.grad *= mask
            o.step()
            h.step()
        return v.detach()

    @torch.no_grad()
    def acc(self, v, sp='t'):
        X, y = {'t': (self.Xt, self.yt), 'v': (self.Xv, self.yv), 'T': (self.Xt_all, self.yt_all)}[sp]
        return float(
            torch.cat([self.fwd(v, x).argmax(1) == q for x, q in zip(X.split(1000), y.split(1000))])
            .float()
            .mean()
        )

    def loss(self, v, j, kd=0.6):
        z = self.fwd(v, self.Xa[j])
        l = F.cross_entropy(z, self.ya[j])
        return (
            l
            if not kd
            else (1 - kd) * l
            + kd * 4 * F.kl_div(F.log_softmax(z / 2, 1), F.softmax(self.Ta[j] / 2, 1), reduction='batchmean')
        )

    def basis(self, K, m, sd):
        return Sketch(self, K, m, sd)


class _Mul(torch.autograd.Function):
    @staticmethod
    def forward(c, S, St, U):
        c.St = St
        return S @ U

    @staticmethod
    def backward(c, g):
        return None, None, c.St @ g


class Sketch:
    """Random subspace for K rows of m coefficients. For each row, each weight adds one coefficient that the
    seed selects, with a random sign and the
    scale of its tensor. A node generates the subspace from the seed and does not store it."""

    def __init__(self, t, K, m, sd):
        g = np.random.default_rng(10_000 * sd + t.seed)
        D = t.D
        ix = (g.integers(0, m, (D, K)) + np.arange(K) * m).astype(np.int64)
        sg = g.integers(0, 2, (D, K)) * 2.0 - 1
        v = (sg * t.scale.numpy()[:, None] * 8 * math.sqrt(m / D)).astype(np.float32)
        import scipy.sparse as sp
        import warnings

        warnings.filterwarnings('ignore', message='Sparse')
        M = sp.csr_matrix((v.ravel(), ix.ravel(), np.arange(0, D * K + 1, K)), shape=(D, K * m))
        M.sort_indices()
        T = M.T.tocsr()
        T.sort_indices()
        f = lambda q: torch.sparse_csr_tensor(
            torch.from_numpy(q.indptr.astype(np.int64)),
            torch.from_numpy(q.indices.astype(np.int64)),
            torch.from_numpy(q.data),
            q.shape,
        )
        self.S, self.St = f(M), f(T)

    def __call__(self, U):
        return _Mul.apply(self.S, self.St, U)


def q8(c, bits=8):
    L = 2 ** (bits - 1) - 1
    s = c.abs().amax(-1, keepdim=True) / L + 1e-9
    return (c / s).round().clamp(-L, L) * s


def ste(c, bits=8):
    return c + (q8(c, bits) - c).detach()


def frame(n, K, seed):
    """n x K matrix of the factors h_nj, a real Fourier matrix. Its rows are 1, cos, sin, cos 2x, sin 2x,
    ... at n equally spaced angles in a random order,
    so its columns are orthogonal and all packets have the same form."""
    th = 2 * math.pi * torch.tensor(np.random.default_rng(77 + seed).permutation(n)).float() / n
    C = [torch.ones(n)]
    for q in range(1, n // 2 + 1):
        C += [math.sqrt(2) * torch.cos(q * th), math.sqrt(2) * torch.sin(q * th)]
    if n % 2 == 0:
        C[n - 1] = torch.cos(n // 2 * th)
    return torch.stack(C[:K], 1)


class MixedPackets:
    """The packets of ENCORE without rehearsal: an update in a random subspace whose packets are c_n =
    Q(sum_j sig_j h_nj M_j), sig_j^2 ~ j^-alpha.
    A node estimates the rows from the packets that it received by linear minimum mean-square error
    estimation.
    """

    def __init__(self, t, K, m, bits, alpha, sd=1):
        self.t, self.K, self.m, self.bits = t, K, m, bits
        self.B = t.basis(K, m, sd)
        sg = torch.arange(1, K + 1).float() ** (-alpha / 2)
        self.sg = sg / sg.pow(2).sum().sqrt()
        self.H = frame(N, K, sd + t.seed)
        self.A = self.H * self.sg
        L = 2 ** (bits - 1) - 1
        # variance of the rounding noise of a packet with unit variance
        self.lam = (2.7 / L) ** 2 / 12
        self.M = torch.zeros(K, m, requires_grad=True)
        self.lg = torch.zeros(3, t.nT, requires_grad=True)

    def rec(self, S):
        A = self.A[S].double()
        return (
            self.sg[:, None].double()
            * (A.T @ torch.linalg.inv(A @ A.T + self.lam * torch.eye(len(S), dtype=torch.double)))
        ).float()

    def Gk(self, k):  # scaling factors of all tensors for k packets
        r = math.log(k / N)
        return torch.exp(self.lg[0] + (self.lg[1] * r + self.lg[2] * r * r))

    def packets(self, hard=True):
        c = self.A @ self.M
        return q8(c.detach(), self.bits) if hard else ste(c, self.bits)

    def weightsE(self, C, Ss):
        U = torch.stack([(self.rec(S) @ C[S]).flatten() for S in Ss], 1)
        G = torch.stack([self.Gk(len(S)) for S in Ss], 1)
        return self.t.t0[:, None] + self.B(U) * G[self.t.lid]

    def fit(self, steps=1500, lr=0.05, lrg=0.02, kd=0.6, seed=0, pw=1.5, E=8, bs=128):
        t = self.t
        ps = [{'params': [self.M], 'lr': lr}, {'params': [self.lg], 'lr': lrg}]
        o = torch.optim.Adam(ps)
        h = torch.optim.lr_scheduler.OneCycleLR(o, [p['lr'] for p in ps], total_steps=steps)
        g = torch.Generator().manual_seed(500 + seed + t.seed)
        rng = np.random.default_rng(500 + seed + t.seed)
        for i in range(steps):
            u = (np.arange(E) + rng.random(E)) / E
            # stratified packet counts
            Ss = [torch.tensor(rng.choice(N, max(1, int(math.ceil(N * q**pw))), replace=False)) for q in u]
            l = t.lossE(self.weightsE(self.packets(False), Ss), g, bs, kd)
            o.zero_grad()
            l.backward()
            o.step()
            h.step()
        with torch.no_grad():
            self.C = self.packets(True)
        return self

    @torch.no_grad()
    def dec(self, S):
        return self.weightsE(self.C, [torch.as_tensor(np.asarray(S))])[:, 0]


class Layered:
    """Updates in a random subspace behind ideal erasure codes. levels = [(K_l, m_l)]: layer l is decoded as
    soon as K_l packets have arrived.
    One level: coded subspace update; several levels: priority encoding transmission (PET)."""

    def __init__(self, t, levels, sd=1, bits=8):
        self.t, self.lv, self.bits = t, levels, bits
        self.B = [t.basis(K, m, sd + 31 * i) for i, (K, m) in enumerate(levels)]
        self.M = [torch.zeros(K, m, requires_grad=True) for K, m in levels]
        self.lg = torch.zeros(3, t.nT, requires_grad=True)

    def weights(self, k, hard=False):
        d = 0.0
        for (K, m), B, M in zip(self.lv, self.B, self.M):
            if k >= K:
                d = d + B((q8(M.detach(), self.bits) if hard else ste(M, self.bits)).reshape(-1, 1))[:, 0]
        if isinstance(d, float):
            return self.t.t0
        last = max(K for K, _ in self.lv if K <= k)
        r = math.log(last / N)
        return self.t.t0 + d * torch.exp(self.lg[0] + (self.lg[1] * r + self.lg[2] * r * r))[self.t.lid]

    def lift(self, U, G):  # expanded coefficients times scaling factors -> weight update
        return U * G[self.t.lid]

    def weightsK(self, ks):  # the same weights for several counts at once; every layer is expanded once
        L = [B(ste(M, self.bits).reshape(-1, 1))[:, 0] for B, M in zip(self.B, self.M)]
        U = torch.stack([sum(q for q, (K, _) in zip(L, self.lv) if k >= K) for k in ks], 1)
        r = torch.tensor([math.log(max(K for K, _ in self.lv if K <= k) / N) for k in ks])
        return self.t.t0[:, None] + self.lift(
            U, torch.exp(self.lg[0][:, None] + (self.lg[1][:, None] * r + self.lg[2][:, None] * r * r))
        )

    def fit(self, steps=1500, lr=0.05, lrg=0.02, kd=0.6, seed=0, pw=1.5, E=4, bs=128):
        t = self.t
        ps = [{'params': self.M, 'lr': lr}, {'params': [self.lg], 'lr': lrg}]
        o = torch.optim.Adam(ps)
        h = torch.optim.lr_scheduler.OneCycleLR(o, [p['lr'] for p in ps], total_steps=steps)
        g = torch.Generator().manual_seed(500 + seed + t.seed)
        rng = np.random.default_rng(500 + seed + t.seed)
        lo = sorted(K for K, _ in self.lv)
        E = 1 if len(lo) == 1 else E
        for i in range(steps):
            u = (np.arange(E) + rng.random(E)) / E
            k = [max(lo[0], int(math.ceil(N * q**pw))) for q in u]
            l = t.lossE(self.weightsK(k), g, bs, kd)
            o.zero_grad()
            l.backward()
            o.step()
            h.step()
        return self

    @torch.no_grad()
    def dec(self, S):
        return self.weights(len(S), True)


def curve(t, dec, ks=KS, draws=6, seed=0, by_count=False, evalf=None):
    """Accuracy for each packet count in ks: mean on validation data, and on test data for each random
    packet set. by_count: only the number of packets matters."""
    rng = np.random.default_rng(9000 + seed + t.seed)
    V, T = [], []
    f = evalf or (lambda S, sp: t.acc(dec(S), sp))
    for k in ks:
        Ss = [rng.choice(N, k, replace=False) for _ in range(1 if (k == N or by_count) else draws)]
        V.append(float(np.mean([f(S, 'v') for S in Ss[:3]])))
        T.append([f(S, 't') for S in Ss])
    return V, T


def summarize(t, V, T, ks=KS):
    """Averages over the packet counts with the activation rule: a count whose validation accuracy does not
    exceed that of the deployed model keeps this model."""
    y = np.array([np.mean(q) if v > t.b_v else t.b_t for v, q in zip(V, T)])
    K = np.arange(1, N + 1)
    full = np.interp(K, ks, y)
    yv = np.array([max(v, t.b_v) for v in V])
    fv = np.interp(K, ks, yv)
    w = -np.log((K - 0.5) / N)
    w /= w.sum()
    return dict(
        acc=y.tolist(),
        auc=float(full.mean()),
        roll=float((w * full).sum()),
        auc_v=float(fv.mean()),
        roll_v=float((w * fv).sum()),
    )
