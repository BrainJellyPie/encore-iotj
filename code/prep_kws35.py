"""Prepares keyword spotting: Speech Commands v2 with 25 known and 10 added words; the test speakers do not
occur in training. Arrays as in prep_data.py.
usage: python prep_kws35.py RAW_FOLDER OUT_FOLDER"""

import numpy as np, tarfile, io, sys, hashlib, wave

D, O = sys.argv[1] + '/', sys.argv[2] + '/'
f32 = np.float32
n, hop, M = 400, 320, 40
f = np.linspace(0, 8000, 257)
mel = lambda f: 2595 * np.log10(1 + f / 700)
p = np.linspace(mel(20), mel(7600), M + 2)
hz = 700 * (10 ** (p / 2595) - 1)
B = np.stack(
    [
        np.maximum(
            0, np.minimum((f - hz[i]) / (hz[i + 1] - hz[i]), (hz[i + 2] - f) / (hz[i + 2] - hz[i + 1]))
        )
        for i in range(M)
    ]
).T.astype(f32)
W = np.hanning(n).astype(f32)
CAP = (820, 200)  # most recordings of a word for training and for testing
X, y, te, cnt = [], [], [], {}
T = tarfile.open(D + 'sc2.tar.gz', 'r|gz')
for m in T:
    if not m.name.endswith('.wav') or '_background' in m.name:
        continue
    w, fn = m.name.split('/')[-2:]
    t = int(int(hashlib.md5(fn.split('_')[0].encode()).hexdigest(), 16) % 100 >= 80)
    if cnt.get((w, t), 0) >= CAP[t]:
        continue
    cnt[w, t] = cnt.get((w, t), 0) + 1
    u = wave.open(io.BytesIO(T.extractfile(m).read()))
    x = np.frombuffer(u.readframes(u.getnframes()), np.int16).astype(f32) / 32768
    x = np.pad(x, (0, max(0, 16000 - len(x))))[:16000]
    G = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * W
    S = np.abs(np.fft.rfft(G, 512)).astype(f32) ** 2
    X.append(np.log(S @ B + 1e-6).T.astype(f32))
    y.append(w)
    te.append(t)
L = sorted(set(y))
r = np.random.default_rng(0)
new = sorted(r.permutation(35)[:10].tolist())
X, y, te = np.stack(X), np.array([L.index(q) for q in y]), np.array(te) == 1
m_, s_ = X[~te].mean((0, 2), keepdims=True), X[~te].std((0, 2), keepdims=True)
X = (X - m_) / s_
k = ~te & ~np.isin(y, new)
np.savez(
    O + 'kws35.npz',
    a0=X[k],
    b0=y[k],
    a=X[~te],
    b=y[~te],
    c=X[te],
    d=y[te],
    new=np.array(new),
    names=np.array(L),
    va=np.array([], int),
)
print('kws35', X[k].shape, X[~te].shape, X[te].shape, [L[i] for i in new])
