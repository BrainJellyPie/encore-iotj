"""Collects the values of the result figures and tables from the result files and the measured losses into
figure_data.json. usage: python collect_data.py
Mean fleet accuracy: accuracy averaged over all links and the 40 slots of a broadcast. All selections use
validation data.
"""

import os, sys, json, numpy as np
from collections import defaultdict
from scipy.stats import binom, t as student

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from analyze import *

ALL = TASKS + NEW
SEEDS = {d: range(5 if d in TASKS else 3) for d in ALL}
UNITS = [(d, s) for d in ALL for s in SEEDS[d]]
ADDED = dict(kws35=10, insect=2, bearing=3, har=2, wisdm=4)  # number of added classes
study = lambda name, d, s: load(name, d, s, 'studies/')
ENC, SUB, CMP = [{u: load(g, *u) for u in UNITS} for g in ('encore', 'subspace', 'compared')]
PRE = {u: study('prepared', *u) for u in UNITS}
# accuracy of full training and of the outdated model
FULL = {u: SUB[u]['full'] for u in UNITS}
BASE = {u: SUB[u]['base'] for u in UNITS}
D = {}
rounded = lambda a, n=5: np.round(np.asarray(a, float), n).tolist()
tc, vc = test_curve, val_curve

# measured losses
FLEET, DEVICES = fleet(), fleet(0.0)
CUM = FLEET['cum']
P, P_ALL = packet_counts(CUM), packet_counts(DEVICES['cum'])
QUARTERS = np.array_split(np.argsort(FLEET['rate'], kind='stable'), 4)
PQ = [packet_counts([CUM[i] for i in q]) for q in QUARTERS]
RATES = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# independent losses with the same rate for all links
PR = {p: np.array([binom.pmf(np.arange(N + 1), t, p) for t in range(1, N + 1)]) for p in RATES}


def fm(W, c):  # fleet mean; W: distribution of packet counts after each slot, c: accuracy for 0 to 40 packets
    return float((W @ c).mean())


def select(candidates, W=P):
    return max(candidates, key=lambda q: fm(W, vc(*q)))


def seeds(f, d):
    return float(np.mean([f(d, s) for s in SEEDS[d]]))


def tasks(f, T=TASKS):
    return float(np.mean([seeds(f, d) for d in T]))


def share(v, d, s):  # recovered improvement in percent
    return 100 * (v - BASE[d, s]) / (FULL[d, s] - BASE[d, s])


def interval(x):  # mean and half width of the 95% confidence interval
    x = np.asarray(x)
    return [float(x.mean()), float(student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5), len(x)]


# candidates of all methods (Table S-III)
def lengths(R, name, L):
    return [(R, f'{name} K={k}') for k in L]


def classifier(R):
    c = [(R, 'Classifier')]
    if R['task'] in ADDED:  # rows of the new classes with repetition, or behind an ideal code
        m = 'Classifier, new rows'
        q = R['methods'][m]
        n = len(R['ks'])
        coded = f"{m} + code K={int(np.ceil(ADDED[R['task']] * 193 / 92))}"
        c += [
            (R, m),
            (
                dict(
                    R,
                    bases={coded: R['bases'][m]},
                    methods={coded: dict(val=[q['val'][-1]] * n, test=[q['test'][-1]] * n)},
                ),
                coded,
            ),
        ]
    return c


def candidates(d, s):
    E, S, C = ENC[d, s], SUB[d, s], CMP[d, s]
    only = lambda R, start: [(R, next(m for m in R['methods'] if m.startswith(start)))]
    return {
        'ENCORE': [(E, 'ENCORE')],
        'ENCORE, fountain code': lengths(E, 'Rehearsed + code', (1, 2, 4, 8)),
        'Coded subspace': lengths(S, 'Subspace + code', (1, 2, 4, 8, 16)),
        'Priority encoding': [(S, m) for m in LAYERS],
        'FHDnn': [(C, 'FHDnn')],
        'Coded TinyTL parameters': only(C, 'TinyTL + code'),
        'Coded DPU': lengths(C, 'DPU + code', (16, 4, 8)),
        'Coded low-rank factors': only(C, 'LoRA + code'),
        'New classifier layer': classifier(C),
        'Low-rank factors, trained with losses': [(C, 'LoRA, trained with losses')],
        'Random subspace': [(S, 'Random subspace')],
        'P2U': [(C, 'P2U')],
        'DPU': [(C, 'DPU')],
        'Low-rank factors': [(C, 'LoRA')],
        'EDEN': [(C, 'EDEN')],
        'Plain weight changes': [(C, 'Weight changes')],
        'Packets of ENCORE without rehearsal': [(S, 'Packets of ENCORE, no rehearsal')],
    }


def prep(d, s, W=P):
    return select(lengths(PRE[d, s], 'Prepared, subspace + code', (1, 2, 4, 8)), W)


# accuracy for 0 to 40 packets and selected version of each method
CV, SELECTED = defaultdict(dict), defaultdict(lambda: defaultdict(list))
for d, s in UNITS:
    for m, c in [*candidates(d, s).items(), ('Prepared', [prep(d, s)])]:
        q = select(c)
        CV[m][d, s] = tc(*q)
        SELECTED[m][d].append(q[1].split('K=')[-1])
    CV['No update'][d, s] = np.full(N + 1, BASE[d, s])
CAND = {u: candidates(*u) for u in UNITS}
OTHERS = [m for m in CAND['kws35', 0] if 'ENCORE' not in m]
assert len(OTHERS) == 14
mean = lambda m, d, s, W=P: fm(W, CV[m][d, s])

# mean fleet accuracy, accuracy after the last slot, weakest quarter of the links, all devices (Tables II
# and S-V to S-VIII)
D['table'] = {
    k: {m: {d: [f(v[d, s]) for s in SEEDS[d]] for d in ALL} for m, v in CV.items()}
    for k, f in dict(
        mean=lambda c: fm(P, c),
        end=lambda c: float((P @ c)[-1]),
        weak=lambda c: fm(PQ[0], c),
        all=lambda c: fm(P_ALL, c),
    ).items()
}
D['full'] = {d: [FULL[d, s] for s in SEEDS[d]] for d in ALL}
D['base'] = {d: [BASE[d, s] for s in SEEDS[d]] for d in ALL}
D['selected'] = {
    m: SELECTED[m]
    for m in ('ENCORE, fountain code', 'Coded subspace', 'Prepared', 'Coded DPU', 'Priority encoding')
}
MAIN = ['ENCORE', 'Coded subspace', 'Priority encoding', 'Prepared']
D['quarters'] = {m: [tasks(lambda d, s: mean(m, d, s, W)) for W in PQ] for m in MAIN}
D['quarter_rate'] = [float(FLEET['rate'][q].mean()) for q in QUARTERS]
D['quarter_lead'] = [
    {
        d: 100
        * (
            seeds(lambda d, s: mean('ENCORE', d, s, W), d)
            - max(seeds(lambda d, s: mean(m, d, s, W), d) for m in OTHERS)
        )
        for d in ALL
    }
    for W in PQ
]

# accuracy against packets and slots (Figs. 3, 4, and 6)
CURVES = MAIN + ['Coded low-rank factors', 'FHDnn', 'DPU']
D['curves'] = {
    d: dict(
        name=NAME[d],
        base=seeds(lambda d, s: BASE[d, s], d),
        full=seeds(lambda d, s: FULL[d, s], d),
        sd=rounded(np.std([CV['ENCORE'][d, s] for s in SEEDS[d]], 0, ddof=1)[1:]),
        mean={m: rounded(np.mean([CV[m][d, s] for s in SEEDS[d]], 0)[1:]) for m in CURVES},
    )
    for d in ALL
}
D['broadcast'] = {
    d: {
        m: rounded(
            np.r_[
                np.mean([CV[m][d, s][0] for s in SEEDS[d]]), P @ np.mean([CV[m][d, s] for s in SEEDS[d]], 0)
            ]
        )
        for m in MAIN
    }
    for d in TASKS
}
order = np.argsort(-FLEET['rate'])
rng = np.random.default_rng(0)
D['reception'] = [
    FLEET['blocks'][i][rng.integers(len(FLEET['blocks'][i]))].tolist()
    for i in order[np.linspace(0, len(order) - 1, 170).astype(int)]
]
# Table S-XI
D['bycount'] = {
    m: rounded(
        [
            np.mean([np.mean([share(CV[m][d, s][k], d, s) for s in SEEDS[d]]) for d in TASKS])
            for k in range(N + 1)
        ],
        2,
    )
    for m in CV
    if m != 'No update'
}
average = lambda m: np.mean([np.mean([CV[m][d, s] for s in SEEDS[d]], 0) for d in TASKS], 0)
by_task = lambda m, d: np.mean([CV[m][d, s] for s in SEEDS[d]], 0)
D['ahead'] = dict(
    design_tasks=[k for k in range(1, N + 1) if average('ENCORE')[k] > max(average(m)[k] for m in OTHERS)],
    **{
        d: [k for k in range(1, N + 1) if by_task('ENCORE', d)[k] > max(by_task(m, d)[k] for m in OTHERS)]
        for d in ALL
    },
)


# size of an update when all of its packets arrive (Fig. 2(a) and Table S-X)
def complete(R, m, d, s):
    b, bv = R['bases'][m]
    q = R['methods'][m]
    return share(np.mean(q['test'][-1]) if q['val'][-1] > bv else BASE[d, s], d, s)


def sizes(f):
    return {d: f(d) for d in TASKS}


D['joint'] = dict(
    random=dict(
        k=[1, 2, 4, 8, 16, 40],
        tasks=sizes(
            lambda d: rounded(
                [
                    seeds(lambda d, s: complete(SUB[d, s], m, d, s), d)
                    for m in [f'Subspace + code K={k}' for k in (1, 2, 4, 8, 16)] + ['Random subspace']
                ],
                3,
            )
        ),
    ),
    rehearsed=dict(
        k=[1, 2, 4, 8, 40],
        tasks=sizes(
            lambda d: rounded(
                [
                    seeds(lambda d, s: complete(ENC[d, s], f'Rehearsed + code K={k}', d, s), d)
                    for k in (1, 2, 4, 8)
                ]
                + [
                    np.mean(
                        [
                            complete(study('rehearsed_40', d, s), 'Rehearsed + code K=40', d, s)
                            for s in range(3)
                        ]
                    )
                ],
                3,
            )
        ),
    ),
)


# what is prepared before deployment (Fig. 2(b) to (d), Tables S-IX and S-XIII); changes in percentage
# points with the same seeds
def one(name, m, d, s, W=P):
    return fm(W, tc(study(name, d, s), m))


CONTROLS = {
    'no rehearsal': lambda d, s: mean('Packets of ENCORE without rehearsal', d, s),
    'prepared model': lambda d, s: one('prepared', 'Prepared, packets of ENCORE', d, s),
    'untrained decoder': lambda d, s: one('untrained_decoder', 'Untrained decoder', d, s),
    'principal directions': lambda d, s: one('principal_directions', 'Principal directions', d, s),
    'only model rehearsed': lambda d, s: one('model_only', 'Only model rehearsed', d, s),
    'only decoder rehearsed': lambda d, s: one('decoder_only', 'Only decoder rehearsed', d, s),
}
change = lambda f, d, S=range(3): [100 * (f(d, s) - mean('ENCORE', d, s)) for s in S]
D['controls'] = {n: {d: change(f, d) for d in ('kws35', 'reloc')} for n, f in CONTROLS.items()}
D['number'] = dict(
    x=[1, 8, 64],
    seeds=[
        [one('invented_changes', f'ENCORE, {T} invented', 'kws35', s) for T in (1, 8)]
        + [mean('ENCORE', 'kws35', s)]
        for s in range(2)
    ],
    none=float(np.mean([mean('Packets of ENCORE without rehearsal', 'kws35', s) for s in range(2)])),
)
D['kinds'] = {
    d: dict(
        none=[mean('Packets of ENCORE without rehearsal', d, s) for s in range(3)],
        one=[mean('ENCORE', d, s) for s in range(3)],
        both=[one('both_kinds', 'ENCORE, both kinds', d, s) for s in range(3)],
        coded=[mean('Coded subspace', d, s) for s in range(3)],
    )
    for d in ('reloc', 'har', 'wisdm')
}
D['other_kind'] = dict(
    other=[one('other_kind', 'ENCORE, other kind', 'reloc', s) for s in range(2)],
    none=[mean('Packets of ENCORE without rehearsal', 'reloc', s) for s in range(2)],
)
WITHOUT = {
    (d, s): one('without_l0', 'ENCORE without L0', d, s) for d in ('reloc', 'mhealth') for s in SEEDS[d]
}
D['without_l0'] = {
    d: [100 * (WITHOUT[d, s] - mean('ENCORE', d, s)) for s in SEEDS[d]] for d in ('reloc', 'mhealth')
}
D['lead_without_l0'] = {
    d: 100
    * (np.mean([WITHOUT[d, s] for s in SEEDS[d]]) - max(seeds(lambda d, s: mean(m, d, s), d) for m in OTHERS))
    for d in ('reloc', 'mhealth')
}
D['packet_design'] = {
    m: {
        d: [
            100 * (one('packet_design', m, d, s) - (WITHOUT[d, s] if d == 'reloc' else mean('ENCORE', d, s)))
            for s in S
        ]
        for d in ('kws35', 'reloc')
    }
    for m, S in (
        ('No losses in rehearsal', range(3)),
        ('One row per packet', range(3)),
        ('Equal variances', range(1)),
    )
}
D['original'] = {d: [ENC[d, s]['original'] for s in SEEDS[d]] for d in ALL}
# original task; changed task before the first packet
D['before'] = {d: [[BASE[d, s], float(CV['ENCORE'][d, s][0])] for s in SEEDS[d]] for d in ALL}
D['longer_training'] = {
    n: {d: [100 * (f(d, s) - mean('Coded subspace', d, s)) for s in range(3)] for d in ('kws35', 'reloc')}
    for n, f in (
        (
            'original data',
            lambda d, s: fm(
                P,
                tc(
                    *select(
                        lengths(
                            study('longer_training', d, s), 'Longer training, subspace + code', (1, 2, 4, 8)
                        )
                    )
                ),
            ),
        ),
        ('invented changes', lambda d, s: mean('Prepared', d, s)),
    )
}
D['one_byte'] = {
    d: [
        100 * (one('one_byte', 'One byte per value', d, s) - one('one_byte', 'Full precision', d, s))
        for s in range(3)
    ]
    for d in ALL
}

# leads for pairs of results with the same seed (Table S-XII)
D['paired'] = {}
for m in ('Coded subspace', 'Priority encoding', 'Prepared'):
    diff = {d: [100 * (mean('ENCORE', d, s) - mean(m, d, s)) for s in SEEDS[d]] for d in ALL}
    diff['mean'] = np.mean([diff[d] for d in TASKS], 0).tolist()
    D['paired'][m] = {d: interval(x) + [int(sum(np.array(x) > 0))] for d, x in diff.items()}


# reception rates and code lengths (Fig. 5(a), Fig. 6(c), Tables S-XIV and S-XV)
def at_rate(m, p, d, s):
    return fm(PR[p], tc(*(prep(d, s, PR[p]) if m == 'Prepared' else select(CAND[d, s][m], PR[p]))))


D['rate'] = dict(x=RATES, **{m: [tasks(lambda d, s: at_rate(m, p, d, s)) for p in RATES] for m in MAIN})
D['rate_lead'] = {
    str(p): {
        d: 100
        * (
            seeds(lambda d, s: at_rate('ENCORE', p, d, s), d)
            - max(seeds(lambda d, s: at_rate(m, p, d, s), d) for m in OTHERS)
        )
        for d in ALL
    }
    for p in RATES
}
D['rate_lead_prepared'] = {
    str(p): {
        d: 100 * seeds(lambda d, s: at_rate('ENCORE', p, d, s) - at_rate('Prepared', p, d, s), d) for d in ALL
    }
    for p in RATES
}
FIXED = {
    'ENCORE': lambda d, s: CV['ENCORE'][d, s],
    **{f'K={k}': (lambda d, s, k=k: tc(ENC[d, s], f'Rehearsed + code K={k}')) for k in (1, 2, 4, 8)},
}
D['fixed'] = dict(
    rates=RATES,
    rows={
        n: dict(
            links=tasks(lambda d, s: fm(P, f(d, s))),
            tasks={d: seeds(lambda d, s: fm(P, f(d, s)), d) for d in TASKS},
            rates=[tasks(lambda d, s: fm(PR[p], f(d, s))) for p in RATES],
        )
        for n, f in FIXED.items()
    },
)
slow = np.round(FLEET['sf']) >= 12
W = packet_counts([CUM[i] for i in np.where(slow)[0]])
D['slowest_rate'] = dict(
    links=int(slow.sum()),
    rate=float(np.median(FLEET['rate'][slow])),
    **{
        m: tasks(lambda d, s: fm(W, tc(*(prep(d, s, W) if m == 'Prepared' else select(CAND[d, s][m], W)))))
        for m in ('ENCORE', 'Prepared', 'Coded subspace')
    },
)

# length of the broadcast (Fig. 5(b) and Table S-XVI): longer broadcasts join random blocks of the same
# link, and each round of 40 slots has a new packet order; seeds 0 to 2
SLOTS = [10, 20, 40, 80, 120, 160, 240, 320, 400]
rng = np.random.default_rng(1)
BLOCKS = [rng.integers(len(b), size=(60, 11)) for b in CUM]
RECEIVED = {}
three = lambda f, n: float(np.mean([np.mean([f(n, d, s) for s in range(3)]) for d in TASKS]))


def received(
    n,
):  # distribution of different packets after n > 40 slots, all received packets, and packets of the first round
    if n not in RECEIVED:
        full, rest = divmod(n, N)
        k = np.stack(
            [
                np.stack(
                    [c[w[:, q], -1] for q in range(full)] + ([c[w[:, full], rest - 1]] if rest else []), 1
                )
                for c, w in zip(CUM, BLOCKS)
            ]
        )
        u = k[:, :, 0].copy()
        g = np.random.default_rng(n)
        for q in range(1, k.shape[2]):
            u = u + g.hypergeometric(N - u, u, k[:, :, q])
        RECEIVED[n] = np.bincount(u.ravel(), minlength=N + 1) / u.size, k.sum(2), k[:, :, 0]
    return RECEIVED[n]


def different(n):
    return P[n - 1] if n <= N else received(n)[0]


def reached(n, K):  # fraction of nodes with at least K packets
    return float(P[n - 1][K:].sum()) if n <= N else float((received(n)[1] >= K).mean())


def coded_end(n, c, b):  # final accuracy with the best code length
    f = lambda q, w: (vc if w == 'v' else tc)(*q)[N]
    k = max(c, key=lambda K: b['v'] + reached(n, K) * (f(c[K], 'v') - b['v']))
    return b['t'] + reached(n, k) * (f(c[k], 't') - b['t'])


def end_encore(n, d, s):
    return float(different(n) @ CV['ENCORE'][d, s])


def end_coded(n, d, s):
    R = SUB[d, s]
    return coded_end(
        n,
        {**{K: (R, f'Subspace + code K={K}') for K in (1, 2, 4, 8, 16)}, 40: (R, 'Random subspace')},
        dict(v=R['base_v'], t=R['base']),
    )


def end_prepared(n, d, s):
    R = PRE[d, s]
    b = R['bases']['Prepared, subspace + code K=1']
    return coded_end(
        n, {K: (R, f'Prepared, subspace + code K={K}') for K in (1, 2, 4, 8)}, dict(v=b[1], t=b[0])
    )


def end_larger(
    n, d, s
):  # after the 40 packets of ENCORE, the server repeats them or sends a larger coded update for the same decoder, whichever is better with validation data
    R = ENC[d, s]
    ct, cv = CV['ENCORE'][d, s], vc(R, 'ENCORE')
    if n <= N:
        return float(different(n) @ ct)
    q = {0: (float(different(n) @ cv), float(different(n) @ ct))}
    _, total, first = received(n)
    for K, (Z, m) in {
        4: (R, 'Rehearsed + code K=4'),
        8: (R, 'Rehearsed + code K=8'),
        40: (study('rehearsed_40', d, s), 'Rehearsed + code K=40'),
    }.items():
        complete_ = total - first >= K
        q[K] = tuple(
            float(np.mean(np.where(complete_, f(Z, m)[N], c[first]))) for f, c in ((vc, cv), (tc, ct))
        )
    return q[max(q, key=lambda K: q[K][0])][1]


D['length'] = dict(
    x=SLOTS,
    ENCORE=[three(end_encore, n) for n in SLOTS],
    coded=[three(end_coded, n) for n in SLOTS],
    larger=[three(end_larger, n) for n in SLOTS],
    prepared={str(n): three(end_prepared, n) for n in SLOTS if n <= 160},
)
AIR = list(range(1, 41)) + list(range(45, 201, 5))
END = {
    k: {n: three(f, n) for n in AIR}
    for k, f in (('encore', end_encore), ('coded', end_coded), ('prepared', end_prepared))
}


def slots_for(
    k, v
):  # slots that a method needs for the final accuracy v, interpolated between the evaluated numbers of slots
    a = END[k]
    p = next((n for n in AIR if a[n] >= v), None)
    i = AIR.index(p) if p else None
    return (
        None
        if p is None
        else (
            float(p)
            if i == 0
            else float(AIR[i - 1] + (v - a[AIR[i - 1]]) / (a[p] - a[AIR[i - 1]]) * (p - AIR[i - 1]))
        )
    )


D['slots'] = {
    str(n): dict(coded=slots_for('coded', END['encore'][n]), prepared=slots_for('prepared', END['encore'][n]))
    for n in (5, 10, 20, 30, 40)
}
D['last_lead_over_prepared'] = max(n for n in AIR if END['encore'][n] > END['prepared'][n])


# packet size, network size, and arriving classes in keyword spotting (Fig. 5(c) to (e))
def best(R, start):
    return fm(P, tc(*select([(R, m) for m in R['methods'] if m.startswith(start)])))


middle = lambda s: [mean('ENCORE', 'kws35', s), mean('Coded subspace', 'kws35', s)]
PS, NS = [], []
for s in range(3):
    R = study('packet_size', 'kws35', s)
    v = [[fm(P, tc(R, f'ENCORE, {b} bytes')), best(R, f'{b} bytes')] for b in (11, 115)]
    PS.append(np.transpose([v[0], middle(s), v[1]]).tolist())
    R = study('network_size', 'kws35', s)
    v = [[fm(P, tc(R, f'ENCORE, width {w}')), best(R, f'width {w}')] for w in (16, 48)]
    NS.append(np.transpose([v[0], middle(s), v[1]]).tolist())
    weights = [R['weights']['16'], SUB['kws35', s]['D'], R['weights']['48']]
for k, x, v in (('packet_size', [11, 48, 115], PS), ('network_size', weights, NS)):
    D[k] = dict(x=x, ENCORE=np.mean(v, 0)[0].tolist(), coded=np.mean(v, 0)[1].tolist(), seeds=v)
D['network_size']['prepared'] = [
    [mean('Prepared', 'kws35', s), best(study('prepared_wide', 'kws35', s), 'Prepared')] for s in range(3)
]


def words(n, s, start):
    R = study('fewer_words', 'kws35', s)
    r = R[f'words {n}']
    return 100 * (best(R, start) - r['base']) / (r['full'] - r['base'])


D['words'] = dict(
    x=[2, 5, 10],
    **{
        m: [[words(n, s, a.format(n=n)) for s in range(3)] for n in (2, 5)]
        + [[share(mean(m, 'kws35', s), 'kws35', s) for s in range(3)]]
        for m, a in (
            ('ENCORE', 'ENCORE, {n} words'),
            ('Coded subspace', '{n} words, subspace'),
            ('Prepared', '{n} words, prepared'),
        )
    },
)

# packets of measured blocks (Fig. 6(d)), recall of each word, and recovered share of the rows (Fig. S1)
B = {d: [study('decoded_blocks', d, s) for s in (0, 1)] for d in ('reloc', 'kws35', 'har')}
D['blocks'] = {
    d: dict(
        predicted=sum([b['predicted'] for b in v], []),
        decoded=sum([b['decoded'] for b in v], []),
        before=max(b['before'] for b in v),
    )
    for d, v in B.items()
}
R = study('class_recall', 'kws35', 0)
o = [c for c in range(35) if c not in R['new']] + R['new']
D['recall'] = dict(
    k=R['k'],
    K=R['K'],
    added=len(R['new']),
    encore=rounded(np.array(R['encore'])[:, o], 4),
    coded=rounded(np.array(R['coded'])[:, o], 4),
)
D['rows'] = json.load(open(RESULTS + 'rows.json'))['share']

# values in the text
first = lambda m, k=1: tasks(lambda d, s: share(CV[m][d, s][k], d, s))
held = np.concatenate([c[:, -1] for c in CUM])
D['text'] = dict(
    recovered_with_one_packet=first('ENCORE'),
    recovered_before_first_packet=first('ENCORE', 0),
    one_packet_without_rehearsal=first('Packets of ENCORE without rehearsal'),
    median_packets_in_a_block=float(np.median(held)),
    blocks_with_at_most_10_packets=float(np.mean(held <= 10)),
    blocks=len(held),
    links=len(CUM),
    devices=len(DEVICES['cum']),
    quartiles_of_the_rate=np.quantile(FLEET['rate'], [0.25, 0.5, 0.75]).tolist(),
    without_first_seed={
        m: float(np.mean([np.mean([mean(m, d, s) for s in range(1, 5)]) for d in TASKS]))
        for m in ('ENCORE', 'Coded subspace', 'Priority encoding')
    },
    activation_rule_changes_encore=any(
        v <= ENC[u]['bases']['ENCORE'][1] for u in UNITS for v in ENC[u]['methods']['ENCORE']['val']
    ),
    decoded_minus_predicted={
        d: 100 * float(np.mean(v['decoded']) - np.mean(v['predicted'])) for d, v in D['blocks'].items()
    },
)


if __name__ == '__main__':
    json.dump(D, open(os.path.join(HERE, 'figure_data.json'), 'w'))
    print(json.dumps(D['text'], indent=1))
