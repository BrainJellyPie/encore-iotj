"""Functions for the analysis of the result files and of the measured losses."""

import os, json, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA = os.path.join(os.environ.get('HOLO_DATA', os.path.join(ROOT, 'data')), '')
RESULTS = os.path.join(ROOT, 'results', '')
N = 40
K = np.arange(1, N + 1)
TASKS = ['kws35', 'reloc', 'insect', 'bearing', 'har']  # design tasks, seeds 0 to 4
NEW = ['mhealth', 'wisdm']  # new tasks, seeds 0 to 2
NAME = dict(
    kws35='Keyword spotting',
    reloc='Moved wearable',
    insect='Insect trap',
    bearing='Bearing monitor',
    har='Activity recognition',
    mhealth='Ankle to wrist',
    wisdm='Smartwatch',
)
# packets needed for each layer of priority encoding
LAYERS = {
    'PET 2 layers': [1, 4],
    'PET 2 layers, wide': [4, 16],
    'PET 3 layers': [1, 3, 8],
    'PET 5 layers': [1, 2, 4, 8, 16],
}


def load(name, d, s, folder=''):
    return json.load(open(RESULTS + folder + f'{name}_{d}_{s}.json'))


def thresholds(m):
    """Packet counts at which the accuracy of a coded method changes; None for methods that change with each
    packet."""
    return [int(m.split('code K=')[1])] if 'code K=' in m else LAYERS.get(m)


def steps(R, m, y, base):
    """Accuracy for 0 to 40 packets from the counts that were evaluated: exact steps for coded methods,
    linear in between for the others."""
    ks = np.array(R['ks'])
    y = np.asarray(y, float)
    th = thresholds(m)
    if th is None:
        return np.r_[base, np.interp(K, ks, y)]
    out = np.full(N + 1, float(base))
    for i, h in enumerate(th):
        hi = th[i + 1] if i + 1 < len(th) else N + 1
        out[h:hi] = y[np.where((ks >= h) & (ks < hi))[0][0]]
    return out


def test_curve(R, m):
    """Test accuracy for 0 to 40 packets. A count whose validation accuracy does not exceed that of the
    deployed model keeps this model."""
    b, bv = R['bases'][m]
    q = R['methods'][m]
    return steps(R, m, [np.mean(t) if v > bv else b for v, t in zip(q['val'], q['test'])], b)


def val_curve(R, m):  # the same with validation data, used for all selections
    b, bv = R['bases'][m]
    q = R['methods'][m]
    return steps(R, m, np.maximum(q['val'], bv), bv)


def fleet(minimum=0.05):
    """Links of the fleet: for each device, the gateway with the highest reception rate. cum: received
    packets after each slot of each block of 40 slots."""
    z = np.load(DATA + 'traces.npz')
    rate, device, link, S = z['pdr'], z['dev'], z['link'], z['S']
    best = {}
    for i, (d, p) in enumerate(zip(device, rate)):
        if d not in best or p > rate[best[d]]:
            best[d] = i
    links = np.array(sorted(i for i in best.values() if rate[i] >= minimum))
    return dict(
        links=links,
        rate=rate[links],
        sf=z['sf'][links],
        blocks=[S[link == i].astype(int) for i in links],
        cum=[np.cumsum(S[link == i], 1) for i in links],
    )


def packet_counts(cum):
    """P_t(k), the fraction of nodes with k packets after slot t: 40 x 41 matrix, all links with the same
    weight."""
    P = np.zeros((N, N + 1))
    for q in cum:
        P += np.stack([np.bincount(q[:, t], minlength=N + 1) for t in range(N)]) / len(q) / len(cum)
    return P


def airtime(sf, size, bw=125e3, cr=1, preamble=8):
    """Airtime of a LoRa frame in seconds; size: bytes of the frame, which are 13 bytes of LoRaWAN, 3 bytes
    of the fragment header, and the update."""
    ts = 2**sf / bw
    de = 1 if sf >= 11 else 0
    n = 8 + max(np.ceil((8 * size - 4 * sf + 28 + 16) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25 + n) * ts
