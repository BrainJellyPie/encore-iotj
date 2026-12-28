"""Prints the result tables of the article and the supplement from figure_data.json. usage: python
print_tables.py"""

import os, sys, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from analyze import TASKS, NEW, NAME

D = json.load(open(os.path.join(HERE, 'figure_data.json')))
ALL = TASKS + NEW
ms = lambda v, n=3: f'{np.mean(v):.{n}f}±{np.std(v, ddof=1):.{n}f}'
line = lambda a, b, w=13: print(f'{a:<40}' + ''.join(f'{x:>{w}}' for x in b))


def head(t):
    print('\n' + t)


if __name__ == '__main__':
    for key, title in (
        ('mean', 'Tables II and S-V. Mean fleet accuracy'),
        ('end', 'Table S-VI. Final fleet accuracy'),
        ('weak', 'Table S-VII. Quarter of the links with the lowest reception rates'),
        ('all', 'Table S-VIII. All devices'),
    ):
        T = {**D['table'][key], 'Full training': D['full']}
        head(title)
        line('', [NAME[d][:12] for d in TASKS] + ['Mean'] + [NAME[d][:12] for d in NEW])
        m5 = lambda m: np.mean([np.mean(T[m][d]) for d in TASKS])
        top = ['ENCORE', 'ENCORE, fountain code', 'Prepared']
        last = ['No update', 'Full training', 'Packets of ENCORE without rehearsal']
        for m in top + sorted((m for m in T if m not in top + last), key=m5, reverse=True) + last:
            line(m, [ms(T[m][d]) for d in TASKS] + [f'{m5(m):.3f}'] + [ms(T[m][d]) for d in NEW])
    head('Table S-IV. Selected code lengths (smallest to largest over the seeds)')
    line('', ['Coded', 'Prepared', 'DPU', 'ENCORE'])
    for d in ALL:
        line(
            NAME[d],
            [
                f'{min(v)} to {max(v)}'
                for m in ('Coded subspace', 'Prepared', 'Coded DPU', 'ENCORE, fountain code')
                for v in [[int(x) for x in D['selected'][m][d]]]
            ],
        )
    head(
        'Table S-IX. Deployed model without any packet: original task and changed task, conventional and rehearsed'
    )
    [
        line(
            NAME[d],
            [
                ms(np.array(D['original'][d])[:, 0]),
                ms(np.array(D['original'][d])[:, 1]),
                ms(np.array(D['before'][d])[:, 0]),
                ms(np.array(D['before'][d])[:, 1]),
            ],
        )
        for d in ALL
    ]
    head('Table S-X. Recovered improvement when all packets arrive (%)')
    for n in ('rehearsed', 'random'):
        q = D['joint'][n]
        print(n)
        line('packets', [NAME[d][:12] for d in TASKS] + ['Mean'])
        [
            line(
                k,
                [f"{q['tasks'][d][i]:.1f}" for d in TASKS]
                + [f"{np.mean([q['tasks'][d][i] for d in TASKS]):.1f}"],
            )
            for i, k in enumerate(q['k'])
        ]
    head('Table S-XI. Recovered improvement by the number of received packets (%)')
    c = (0, 1, 2, 4, 8, 16, 32, 40)
    line('', c, 8)
    [line(m, [f'{v[k] + 0.:.1f}' for k in c], 8) for m, v in D['bycount'].items()]
    head(
        'Table S-XII. Lead of ENCORE for pairs with the same seed: points, half width of the 95% interval, seeds ahead'
    )
    line('', D['paired'], 24)
    for d in [*ALL, 'mean']:
        line(
            NAME.get(d, 'Mean of the design tasks'),
            [f'{a:.1f}±{b:.1f}  {w}/{n}' for a, b, n, w in (q[d] for q in D['paired'].values())],
            24,
        )
    head('Table S-XIII. Kinds of change in rehearsal')
    line('', ['None', 'One', 'Both', 'Coded'])
    [line(NAME[d], [ms(q[k]) for k in ('none', 'one', 'both', 'coded')]) for d, q in D['kinds'].items()]
    print(
        'rehearsed only for the other kind, moved wearable, two seeds: %.3f, without rehearsal %.3f'
        % (np.mean(D['other_kind']['other']), np.mean(D['other_kind']['none']))
    )
    head('Table S-XIV. ENCORE and its version with one code length')
    F = D['fixed']
    R = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    line('', ['links'] + R, 8)
    [
        line(n, [f"{q['links']:.3f}"] + [f"{q['rates'][F['rates'].index(p)]:.3f}" for p in R], 8)
        for n, q in F['rows'].items()
    ]
    head('Table S-XV. Lead of ENCORE over the best of the 14 compared methods (points)')
    line('', R, 8)
    [line(NAME[d], [f"{D['rate_lead'][str(p)][d]:.1f}" for p in R], 8) for d in ALL]
    head('Table S-XVI. Slots for the final accuracy of ENCORE after 5, 10, 20, 30, and 40 slots')
    [line(k, [f'{q[k]:.1f}' for q in D['slots'].values()], 8) for k in ('coded', 'prepared')]
    if 'known' in D:
        head('Table S-XVII. Standardization: ENCORE, coded subspace, prepared')
        [
            line(f'{NAME[d]}, {n}', [ms(np.array(v[d])[:, i]) for i in range(3)])
            for n, v in D['known'].items()
            for d in v
        ]
    head('Other values')
    f = lambda q: {k: np.round(v, 2).tolist() for k, v in q.items()}
    print(
        'change without the term L0 (points)',
        {d: round(float(np.mean(v)), 1) for d, v in D['without_l0'].items()},
        'remaining lead',
        f(D['lead_without_l0']),
    )
    print(
        'packet design, change (points)',
        {m: {d: round(float(np.mean(v)), 1) for d, v in q.items()} for m, q in D['packet_design'].items()},
    )
    print(
        'coded subspace update after longer training, change (points)',
        {m: {d: round(float(np.mean(v)), 1) for d, v in q.items()} for m, q in D['longer_training'].items()},
    )
    print(
        'one byte per value, largest change (points) %.2f'
        % max(abs(x) for v in D['one_byte'].values() for x in v)
    )
    print(
        'packet counts with ENCORE ahead of all compared methods',
        {k: f'{min(v)} to {max(v)}, {len(v)} counts' for k, v in D['ahead'].items()},
    )
    print(
        'smallest lead within a quarter of the links (points) %.1f'
        % min(v for q in D['quarter_lead'] for v in q.values())
    )
    print('slowest data rate', D['slowest_rate'])
    print('ENCORE ahead of the prepared version up to', D['last_lead_over_prepared'], 'slots')
