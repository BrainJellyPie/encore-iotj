"""Reception sequences from the LoED record of LoRaWAN uplinks. The frame counter of a device tells which
frames a gateway missed.
usage: python prep_traces.py RAW_FOLDER OUT_FOLDER
Arrays of traces.npz: S blocks of 40 consecutive frames (received or not), link of each block; for each link
sf spreading factor, pdr reception rate, gw gateway, dev device.
"""

import numpy as np, pandas as pd, zipfile, sys

D, O = sys.argv[1] + '/', sys.argv[2] + '/'
z = zipfile.ZipFile(D + 'loed.zip')
F = [n for n in z.namelist() if n.endswith('.csv') and not n.startswith('__MACOSX')]
P = []
for n in F:
    d = pd.read_csv(
        z.open(n),
        usecols=['time', 'device_address', 'gateway', 'crc_status', 'spreading_factor', 'mtype', 'fcnt'],
        dtype=str,
        on_bad_lines='skip',
    )
    d = d[(d.crc_status == '1') & d.mtype.isin(['010', '100', '10'])]
    d['t'] = pd.to_datetime(d.time, errors='coerce', utc=True, format='ISO8601')
    P.append(d.dropna(subset=['t', 'fcnt', 'device_address']).drop(columns=['time', 'crc_status', 'mtype']))
d = pd.concat(P)
d['fcnt'] = pd.to_numeric(d.fcnt, errors='coerce')
d = d.dropna(subset=['fcnt'])
d['fcnt'] = d.fcnt.astype(int)
d['sf'] = pd.to_numeric(d.spreading_factor, errors='coerce')
d = d.sort_values('t')
print(
    'valid uplinks',
    len(d),
    'devices',
    d.device_address.nunique(),
    'gateways',
    d.gateway.nunique(),
    flush=True,
)
W = 40
seqs, meta = [], []
for (dev, gw), g in d.groupby(['device_address', 'gateway'], sort=False):
    if len(g) < 30:
        continue
    f = g.fcnt.to_numpy()
    t = g.t.astype('int64').to_numpy()
    unit = 1e9 if g.t.dt.unit == 'ns' else {'us': 1e6, 'ms': 1e3, 's': 1}[g.t.dt.unit]
    t = t / unit
    sf = g.sf.to_numpy()
    df = np.diff(f)
    dt = np.diff(t)
    # the counter moves forward by a plausible amount
    ok = np.where((df > 0) & (df < 400) & (dt < 5 * 86400))[0]
    if len(ok) < 20:
        continue
    per = np.median(dt[ok] / df[ok])
    good = (df > 0) & (df < 400) & (dt < np.maximum(20 * per * df, 3600)) | (df == 0)
    cut = np.r_[0, np.where(~good)[0] + 1, len(f)]
    w = []
    for a, b in zip(cut[:-1], cut[1:]):
        u, i = np.unique(f[a:b], return_index=True)
        if len(u) < 3 or u[-1] - u[0] < W:
            continue
        bits = np.zeros(u[-1] - u[0] + 1, bool)
        bits[u - u[0]] = True
        # the received frame that starts a sequence is not counted
        bits = bits[1:]
        for j in range(0, len(bits) - W + 1, W):
            w.append(bits[j : j + W])
    if len(w) < 5:
        continue
    w = np.array(w)
    r = np.random.default_rng(len(seqs))
    w = w[r.permutation(len(w))[:25]]
    seqs.append(w)
    meta.append((dev, gw, np.nanmedian(sf), w.mean(), len(w), per))
link = np.concatenate([[i] * len(w) for i, w in enumerate(seqs)])
S = np.concatenate(seqs)
sf = np.array([m[2] for m in meta])
pdr = np.array([m[3] for m in meta])
g = np.unique([m[1] for m in meta], return_inverse=True)[1]
print(
    'links',
    len(meta),
    'windows',
    S.shape,
    'PDR quantiles',
    np.quantile(pdr, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]).round(3),
    'SF',
    np.unique(sf, return_counts=True),
    'gateways',
    np.bincount(g),
)
b = S.astype(int)
p11 = (b[:, 1:] & b[:, :-1]).sum() / b[:, :-1].sum()
p01 = (b[:, 1:] & (1 - b[:, :-1])).sum() / (1 - b[:, :-1]).sum()
print(
    'P(recv|recv) %.3f P(recv|lost) %.3f' % (p11, p01),
    'count quantiles',
    np.quantile(S.sum(1), [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]),
)
np.savez(
    O + 'traces.npz',
    S=S,
    link=link,
    sf=sf,
    pdr=pdr,
    gw=g,
    per=np.array([m[5] for m in meta]),
    dev=np.unique([m[0] for m in meta], return_inverse=True)[1],
)
print('devices', len({m[0] for m in meta}))
