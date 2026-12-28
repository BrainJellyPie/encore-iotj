"""Prepares four of the five design tasks: activity recognition, insect trap, bearing monitor, and moved
wearable.
usage: python prep_data.py RAW_FOLDER OUT_FOLDER
Arrays of each .npz file: a0, b0 signals and labels before deployment; a, b labeled data after the change;
c, d test data after the change; new: added classes.
"""

import numpy as np, zipfile, io, os, sys

D, O = sys.argv[1] + '/', sys.argv[2] + '/'
os.makedirs(O, exist_ok=True)
f32 = np.float32


def save(name, a0, b0, a, b, c, d, new, names, va=None):
    np.savez(
        O + name + '.npz',
        a0=a0.astype(f32),
        b0=b0.astype(int),
        a=a.astype(f32),
        b=b.astype(int),
        c=c.astype(f32),
        d=d.astype(int),
        new=np.array(new),
        names=np.array(names),
        va=np.array([] if va is None else va, int),
    )
    print(
        name,
        'base',
        a0.shape,
        'update',
        a.shape,
        'test',
        c.shape,
        'new',
        new,
        'test counts',
        np.bincount(d),
        flush=True,
    )


def har():  # activity recognition with a smartphone; sitting and standing are added
    z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(D + 'har.zip').read('UCI HAR Dataset.zip')))
    R = 'UCI HAR Dataset/'
    ch = [
        'body_acc_x',
        'body_acc_y',
        'body_acc_z',
        'body_gyro_x',
        'body_gyro_y',
        'body_gyro_z',
        'total_acc_x',
        'total_acc_y',
        'total_acc_z',
    ]

    def ld(s):
        X = np.stack(
            [np.loadtxt(io.BytesIO(z.read(f'{R}{s}/Inertial Signals/{q}_{s}.txt')), dtype=f32) for q in ch], 1
        )
        return X, np.loadtxt(io.BytesIO(z.read(f'{R}{s}/y_{s}.txt')), dtype=int) - 1

    a, b = ld('train')
    c, d = ld('test')
    m, s = a.mean((0, 2), keepdims=True), a.std((0, 2), keepdims=True)
    a, c = (a - m) / s, (c - m) / s
    new = [3, 4]
    k = ~np.isin(b, new)
    save('har', a[k], b[k], a, b, c, d, new, ['walk', 'upstairs', 'downstairs', 'sit', 'stand', 'lie'])


def insect():  # optical wingbeat trap; both sexes of Culex stigmatosoma are added
    X = np.load(D + 'ins_InsectSound_X.npy').reshape(-1, 600)
    y = np.load(D + 'ins_InsectSound_y.npy').astype(int)
    r = np.random.default_rng(0)
    I = np.concatenate([r.permutation(np.where(y == c)[0])[:2800] for c in range(10)])
    te = np.concatenate([I[c * 2800 + 2400 : (c + 1) * 2800] for c in range(10)])
    tr = np.setdiff1d(I, te)

    def feat(x):
        x = x - x.mean(1, keepdims=True)
        G = np.lib.stride_tricks.sliding_window_view(x, 256, axis=1)[:, ::12] * np.hanning(256)
        S = np.abs(np.fft.rfft(G, 512, axis=2)) ** 2
        S = S[:, :, 4:164].reshape(len(x), -1, 80, 2).mean(3)
        return np.log(S + 1e-7).transpose(0, 2, 1).astype(f32)

    A = {
        k: np.concatenate([feat(X[i]) for i in np.array_split(ix, 20)]) for k, ix in (('tr', tr), ('te', te))
    }
    m, sd = A['tr'].mean((0, 2), keepdims=True), A['tr'].std((0, 2), keepdims=True)
    a, c = (A['tr'] - m) / sd, (A['te'] - m) / sd
    new = [6, 7]
    k = ~np.isin(y[tr], new)
    save(
        'insect',
        a[k],
        y[tr][k],
        a,
        y[tr],
        c,
        y[te],
        new,
        [
            'Aedes F',
            'Aedes M',
            'Fruit fly',
            'House fly',
            'Quinx F',
            'Quinx M',
            'Stigma F',
            'Stigma M',
            'Tarsalis F',
            'Tarsalis M',
        ],
    )


def bearing():  # drive-end vibration; three outer-race faults are added; motor loads 1 and 2 for training, load 0 for validation, load 3 for testing
    import pyarrow.parquet as pq

    rows = (
        pq.read_table(D + 'cwru_train.parquet').to_pylist()
        + pq.read_table(D + 'cwru_test.parquet').to_pylist()
    )
    L = ['normal', 'B007', 'B014', 'B021', 'IR007', 'IR014', 'IR021', 'OR007', 'OR014', 'OR021']
    X, y, ld = [], [], []
    for q in rows:
        if q['channel'] != 'DE':
            continue
        nm = 'normal' if q['label'] == 'normal' else q['key'].split(';')[2].split('_')[0]
        if '@' in nm:
            if not nm.endswith('@6'):
                continue
            nm = nm.split('@')[0]
        if nm not in L:
            continue
        x = np.asarray(q['signal'], f32)
        w = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256][:460]
        if q['motor_load'] in (0, 3):
            w = w[::2]
        X.append(w)
        y += [L.index(nm)] * len(w)
        ld += [int(q['motor_load'])] * len(w)
    X, y, ld = np.concatenate(X)[:, None], np.array(y), np.array(ld)
    X = X - X.mean(2, keepdims=True)
    tr = (ld == 1) | (ld == 2)
    use = ld < 3
    sd = np.sqrt((X[tr] ** 2).mean())
    X = np.arcsinh(X / sd * 3)
    new = [7, 8, 9]
    k = tr & ~np.isin(y, new)
    save('bearing', X[k], y[k], X[use], y[use], X[ld == 3], y[ld == 3], new, L, np.where(ld[use] == 0)[0])


def reloc():  # 19 daily and sports activities; the unit moves from the chest to the right leg; the last quarter of each recording is the test set
    z = zipfile.ZipFile(D + 'dsa.zip')
    X, y, s = [], [], []
    for n in sorted(z.namelist()):
        if not n.endswith('.txt'):
            continue
        _, a, p, _f = n.split('/')
        v = np.array([l.split(b',') for l in z.read(n).split()], dtype=f32)
        X.append(v.T)
        y.append(int(a[1:]) - 1)
        s.append(int(_f[1:3]))
    X, y, s = np.stack(X), np.array(y), np.array(s)
    # torso and right-leg accelerometer + gyroscope
    T, L = X[:, 0:6], X[:, 27:33]
    tr = s <= 45
    m, sd = T[tr].mean((0, 2), keepdims=True), T[tr].std((0, 2), keepdims=True)
    T, L = (T - m) / sd, (L - m) / sd
    # held-out chest recordings for the accuracy in the original position
    np.savez(O + 'reloc_own.npz', X=T[~tr].astype(f32), y=y[~tr])
    save('reloc', T[tr], y[tr], L[tr], y[tr], L[~tr], y[~tr], [], [f'A{i + 1}' for i in range(19)])


if __name__ == '__main__':
    for f in (har, insect, bearing, reloc):
        if not os.path.exists(O + f.__name__ + '.npz'):
            f()
