"""Prepares the two new tasks, which were not used for design decisions: ankle to wrist and smartwatch.
Arrays as in prep_data.py.
usage: python prep_external.py RAW_FOLDER OUT_FOLDER"""

from prep_data import *


def mhealth():  # 12 activities at 50 Hz; the unit moves from the left ankle to the right wrist; subjects 8 to 10 are the test set
    z = zipfile.ZipFile(D + 'mhealth.zip')
    X, y, s = [], [], []
    for u in range(1, 11):
        v = np.loadtxt(io.BytesIO(z.read(f'MHEALTHDATASET/mHealth_subject{u}.log')), dtype=f32)
        l = v[:, 23].astype(int)
        cut = np.r_[0, np.nonzero(np.diff(l))[0] + 1, len(l)]
        for a, b in zip(cut, cut[1:]):
            if l[a] and b - a >= 128:
                w = np.lib.stride_tricks.sliding_window_view(v[a:b, :21], 128, axis=0)[::32]
                X.append(w)
                y += [l[a] - 1] * len(w)
                s += [u] * len(w)
    X, y, s = np.concatenate(X), np.array(y), np.array(s)
    # left-ankle and right-wrist accelerometer + gyroscope
    T, L = X[:, 5:11], X[:, 14:20]
    tr = s <= 7
    m, sd = T[tr].mean((0, 2), keepdims=True), T[tr].std((0, 2), keepdims=True)
    T, L = (T - m) / sd, (L - m) / sd
    np.savez(O + 'mhealth_own.npz', X=T[~tr].astype(f32), y=y[~tr])
    save(
        'mhealth',
        T[tr],
        y[tr],
        L[tr],
        y[tr],
        L[~tr],
        y[~tr],
        [],
        ['stand', 'sit', 'lie', 'walk', 'stairs', 'bend', 'arms', 'crouch', 'cycle', 'jog', 'run', 'jump'],
    )


def wisdm():  # smartwatch accelerometer at 20 Hz, 18 activities; dribbling, writing, clapping, and folding clothes are added; the ten highest subject numbers are the test set
    z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(D + 'wisdm.zip').read('wisdm-dataset.zip')))
    L = 'ABCDEFGHIJKLMOPQRS'
    X, y, s = [], [], []
    r = np.random.default_rng(0)
    for n in sorted(
        q for q in z.namelist() if '/raw/watch/accel/' in q and q.endswith('_watch.txt') and '/data_' in q
    ):
        rows = [l.rstrip(b';\r ').split(b',') for l in z.read(n).split(b'\n') if l.count(b',') >= 5]
        c = np.array([q[1].decode() for q in rows])
        v = np.array([[q[3], q[4], q[5].rstrip(b';')] for q in rows]).astype(f32)
        u = int(rows[0][0])
        for k in L:
            w = v[c == k]
            if len(w) >= 128:
                w = np.lib.stride_tricks.sliding_window_view(w, 128, axis=0)[::64]
                X.append(w)
                y += [L.index(k)] * len(w)
                s += [u] * len(w)
    X, y, s = np.concatenate(X), np.array(y), np.array(s)
    T = s >= 1641
    I = lambda m, n: np.sort(
        np.concatenate([r.permutation(np.nonzero(m & (y == c))[0])[:n] for c in range(18)])
    )
    tr, te = I(~T, 1200), I(T, 300)
    m, sd = X[tr].mean((0, 2), keepdims=True), X[tr].std((0, 2), keepdims=True)
    a, c = (X[tr] - m) / sd, (X[te] - m) / sd
    new = [14, 15, 16, 17]
    k = ~np.isin(y[tr], new)
    print('subjects', len(np.unique(s[tr])), len(np.unique(s[te])))
    save('wisdm', a[k], y[tr][k], a, y[tr], c, y[te], new, list(L))


if __name__ == '__main__':
    for f in (mhealth, wisdm):
        if not os.path.exists(O + f.__name__ + '.npz'):
            f()
