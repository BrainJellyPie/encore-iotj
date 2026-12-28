"""Preparations without rehearsal, which serve as controls: the prepared model, longer training on the
original data, and a decoder from principal directions."""

from rehearse import *


def _noise(tasks_or_spec, g):
    spec = tasks_or_spec if isinstance(tasks_or_spec, bool) else tasks_or_spec.spec
    nz = 0.3 if spec else 0.0
    return lambda x: x + nz * torch.randn(x.shape, generator=g) if nz else x


def _keep_loss(t, th, J, j, keep):  # two terms that protect the original task, as in rehearsal
    x0 = t.X0[j]
    z = t.fwd(th, J(x0))
    return (1 - keep) * F.cross_entropy(z, t.y0[j]), keep * 4 * F.kl_div(
        F.log_softmax(z / 2, 1), F.softmax(t.fwd(t.t0, x0).detach() / 2, 1), reduction='batchmean'
    )


def prepared_model(t, tasks, steps=10000, lr=1e-3, keep=0.7, E=8, bs=128):
    """The conventionally trained model, trained further on the invented changes for as many steps as
    rehearsal, without decoder and packets."""
    return (
        _added_classes(t, tasks, steps, lr, keep, E, bs)
        if len(t.new)
        else _moved_sensor(t, tasks, steps, lr, keep, E, bs)
    )


def _added_classes(t, tasks, steps, lr, keep, E, bs):
    """Each invented change has its own temporary classifier rows for its pseudo-classes, such that
    different changes do not contradict each other."""
    ix = torch.tensor(
        sum(
            (
                list(range(t.off[12] + c * 8 * t.w, t.off[12] + (c + 1) * 8 * t.w)) + [t.off[13] + c]
                for c in map(int, t.new)
            ),
            [],
        )
    )
    th = t.t0.clone().requires_grad_(True)
    H = t.t0[ix][:, None].repeat(1, tasks.T).requires_grad_(True)
    o = torch.optim.Adam([{'params': [th], 'lr': lr}, {'params': [H], 'lr': 3e-3}])
    h = torch.optim.lr_scheduler.OneCycleLR(o, [lr, 3e-3], total_steps=steps)
    g = torch.Generator().manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    J = _noise(tasks, g)
    for _ in range(steps):
        ta = rng.choice(tasks.T, E, replace=False)
        B = [tasks.batch(int(a), bs // E, g) for a in ta]
        V = th[:, None].repeat(1, E).index_copy(0, ix, H[:, torch.tensor(ta)])
        j = torch.randint(len(t.X0), (bs // 2,), generator=g)
        k = _keep_loss(t, th, J, j, keep)
        l = (
            F.cross_entropy(
                t.fwdE(V, J(torch.stack([b[0] for b in B]))).flatten(0, 1), torch.cat([b[1] for b in B])
            )
            + k[0]
            + k[1]
        )
        o.zero_grad()
        l.backward()
        o.step()
        h.step()
    return th.detach()


def _moved_sensor(t, tasks, steps, lr, keep, E, bs):
    """The labels stay the same, and one classifier serves all invented changes."""
    th = t.t0.clone().requires_grad_(True)
    o = torch.optim.Adam([th], lr=lr)
    h = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps)
    g = torch.Generator().manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    J = _noise(tasks, g)
    for _ in range(steps):
        q = [tasks.batch(int(a), bs // E, g) for a in rng.integers(0, tasks.T, E)]
        x = torch.cat([a for a, _ in q])
        y = torch.cat([a for _, a in q])
        j = torch.randint(len(t.X0), (bs // 2,), generator=g)
        k = _keep_loss(t, th, J, j, keep)
        l = F.cross_entropy(t.fwd(th, J(x)), y) + k[0] + k[1]
        o.zero_grad()
        l.backward()
        o.step()
        h.step()
    return th.detach()


def longer_training(t, steps=10000, lr=1e-3):
    """The conventionally trained model, trained further for as many steps as rehearsal on its original data
    alone."""
    th = t.t0.clone().requires_grad_(True)
    o = torch.optim.Adam([th], lr=lr)
    h = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps)
    g = torch.Generator().manual_seed(t.seed)
    J = _noise(t.X0.shape[1] >= 12, g)
    for _ in range(steps):
        j = torch.randint(len(t.X0), (192,), generator=g)
        l = F.cross_entropy(t.fwd(th, J(t.X0[j])), t.y0[j])
        o.zero_grad()
        l.backward()
        o.step()
        h.step()
    return th.detach()


def principal_directions(t, tasks, steps=300, b=64, G=8, lr=3e-3):
    """Decoder whose factors are the principal directions of separately trained updates, one for each
    invented change."""
    g = torch.Generator().manual_seed(5 + t.seed)
    D = []
    for a in range(0, tasks.T, G):
        V = t.t0[:, None].repeat(1, G).requires_grad_(True)
        o = torch.optim.AdamW([V], lr=lr, weight_decay=1e-3)
        h = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps)
        for _ in range(steps):
            q = [tasks.batch(a + i, b, g) for i in range(G)]
            X = torch.stack([x for x, _ in q])
            y = torch.stack([y for _, y in q])
            X = X + 0.3 * torch.randn(X.shape, generator=g) if tasks.spec else X
            z = t.fwdE(V, X)
            l = F.cross_entropy(z.flatten(0, 1), y.flatten()) * G
            o.zero_grad()
            l.backward()
            o.step()
            h.step()
        D.append((V - t.t0[:, None]).detach())
    D = torch.cat(D, 1)
    dec = Decoder(t)
    with torch.no_grad():
        for i, sh in enumerate(t.shapes):
            if len(sh) == 1:
                continue
            W = D[t.off[i] : t.off[i + 1]].T.reshape(-1, sh[0], int(np.prod(sh[1:])))
            ri = dec.V[i].shape[1]
            w, Q = torch.linalg.eigh(torch.einsum('eoi,eoj->ij', W, W))
            v = Q[:, -ri:].flip(1) * w[-ri:].flip(0).clamp_min(0).sqrt()
            dec.V[i].copy_(v * math.sqrt(v.shape[0]) / v.norm())
            if i in dec.U:
                ro = dec.U[i].shape[1]
                w, Q = torch.linalg.eigh(torch.einsum('eoi,epi->op', W, W))
                dec.U[i].copy_(Q[:, -ro:].flip(1))
    return dec.freeze()
