"""Mean fleet accuracy when the inputs are standardized with the statistics of the known classes alone
(Section S-VI-F and Table S-XVII).
usage: python known_statistics.py      after run_known_statistics.py and collect_data.py; adds the values to
figure_data.json
"""

from collect_data import *

KNOWN = ('kws35', 'insect', 'har', 'wisdm')
L16 = (1, 2, 4, 8, 16)
R3 = {(d, s): load('known', d, s, 'known/') for d in KNOWN for s in range(3)}
PREPARED = 'Prepared, subspace + code'


def values(d, s):
    R = R3[d, s]
    return [
        fm(P, tc(R, 'ENCORE')),
        fm(P, tc(*select(lengths(R, 'Subspace + code', L16)))),
        fm(P, tc(*select(lengths(R, PREPARED, L16)))),
    ]


def end(n, d, s, L):
    R = R3[d, s]
    b = R['bases'][f'{PREPARED} K=1']
    return coded_end(n, {K: (R, f'{PREPARED} K={K}') for K in L}, dict(v=b[1], t=b[0]))


if __name__ == '__main__':
    K = {d: np.array([values(d, s) for s in range(3)]).tolist() for d in KNOWN}
    A = {
        d: [[mean(m, d, s) for m in ('ENCORE', 'Coded subspace', 'Prepared')] for s in range(3)]
        for d in KNOWN
    }
    gain = {
        n: 100 * float(np.mean([end(n, d, s, L16) - end(n, d, s, L16[:-1]) for d in KNOWN for s in range(3)]))
        for n in (5, 10, 20, 30, 40, 50, 80, 110, 160)
    }
    print(
        'change of the final accuracy of the prepared version by a code length of 16 packets, in points',
        {n: round(v, 2) for n, v in gain.items()},
    )
    print(
        'code length 16 selected for the measured links',
        any('K=16' in select(lengths(R, PREPARED, L16))[1] for R in R3.values()),
    )
    f = os.path.join(HERE, 'figure_data.json')
    Q = json.load(open(f))
    Q['known'] = dict(known=K, all=A)
    json.dump(Q, open(f, 'w'))
