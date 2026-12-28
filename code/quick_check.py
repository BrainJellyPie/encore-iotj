"""Checks the installation in about a minute with small random signals, without any data set. usage: python
quick_check.py
Tests the two properties of the packets that the article proves, and runs each method for a few steps. The
accuracies have no meaning here.
"""

import os, sys, tempfile, numpy as np

FOLDER = tempfile.TemporaryDirectory()
os.environ['HOLO_DATA'] = FOLDER.name
os.makedirs(os.path.join(FOLDER.name, 'arrays'))
r = np.random.default_rng(0)


def signals(n, C, L, classes):
    y = np.arange(n) % classes
    x = np.sin(np.arange(L) * (0.05 + 0.05 * y[:, None, None]) + r.random((n, C, 1)) * 6) + 0.3 * r.normal(
        size=(n, C, L)
    )
    return x.astype(np.float32), y


def write(name, new, C=9, L=128, classes=6):
    a, b = signals(1200, C, L, classes)
    c, d = signals(300, C, L, classes)
    k = ~np.isin(b, new)
    np.savez(
        os.path.join(FOLDER.name, 'arrays', name + '.npz'),
        a0=a[k],
        b0=b[k],
        a=a,
        b=b,
        c=c,
        d=d,
        new=np.array(new),
        names=np.array([str(i) for i in range(classes)]),
        va=np.array([], int),
    )


write('har', [3, 4])
write('reloc', [], C=6, L=125)
from prepared import *
import baselines as BL


def shares(H, sg, lam, S):  # recovered share of each row
    A = (H[S] * sg).double()
    return (A * torch.linalg.solve(A @ A.T + lam * torch.eye(len(S), dtype=torch.double), A)).sum(0)


def check(name, ok):
    print('%-62s %s' % (name, 'ok' if ok else 'FAILED'), flush=True)
    ok or sys.exit(1)


if __name__ == '__main__':
    H = frame(N, N, 5)
    check(
        'packets contain orthogonal mixtures of the rows',
        torch.allclose(H @ H.T, N * torch.eye(N), atol=1e-3),
    )
    sg = torch.arange(1, N + 1).float() ** -1.5
    sg = sg / sg.pow(2).sum().sqrt()
    p = r.permutation(N)
    v = [shares(H, sg, 0.0124, p[:k]) for k in range(1, N + 1)]
    check(
        'an additional packet does not reduce the share of any row',
        all((b - a).min() > -1e-9 for a, b in zip(v, v[1:])),
    )
    check('k packets recover less than k rows in total', all(q.sum() < k + 1 for k, q in enumerate(v)))
    check(
        'all packets recover sigma^2 / (sigma^2 + lambda / N)',
        torch.allclose(v[-1], (sg.double() ** 2 / (sg.double() ** 2 + 0.0124 / N)), atol=1e-4),
    )
    Q = dict(steps=20)
    for ds in ('har', 'reloc'):
        t = Task(ds, 0, steps=(60, 60))
        ok = (
            lambda f, S=(3, 17, 30): bool(torch.isfinite(f(np.array(S))).all()) and len(f(np.array(S))) == t.D
        )
        M = {
            'plain weight changes': BL.weight_changes(t),
            'EDEN': BL.eden(t),
            'DPU': BL.dpu(t, **Q),
            'coded DPU': BL.dpu(t, 4, **Q),
            'low-rank factors': BL.lora(t, 'plain', **Q)[0],
            'low-rank factors, trained with losses': BL.lora(t, 'losses', **Q)[0],
            'coded low-rank factors': BL.lora(t, 'coded', **Q)[0],
            'classifier layer': BL.classifier(t, **Q),
            'TinyTL': BL.tinytl(t, **Q)[0],
            'P2U': BL.p2u(t, **Q),
            'random subspace': BL.subspace_uncoded(t, **Q),
            'coded subspace update': Layered(t, [(2, 92)], bits=4).fit(**Q).dec,
            'priority encoding': Layered(t, [(1, 46), (4, 46)], bits=4).fit(**Q).dec,
        }
        for n, f in M.items():
            check(f'{ds}: {n}', ok(f))
        check(f'{ds}: FHDnn', 0 <= BL.fhdnn(t)(np.array([3, 17]), 't') <= 1)
        tasks = PseudoTasks(t, 16)
        code = rehearse(t, Code(Decoder(t)), tasks, steps=20)
        q = rehearsed_task(t, code.th)
        check(f'{ds}: rehearsal and ENCORE', ok(Encore(q, code).fit(**Q).dec))
        check(
            f'{ds}: rehearsed update behind an erasure code',
            ok(RehearsedLayered(q, code, [(2, 92)]).fit(**Q).dec),
        )
        check(f'{ds}: prepared model', len(prepared_model(t, tasks, steps=20)) == t.D)
    print('The installation works.')
