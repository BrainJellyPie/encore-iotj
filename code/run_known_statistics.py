"""Input standardization with the statistics of the known classes alone (Section S-VI-F and Table S-XVII).
usage: python run_known_statistics.py TASK SEED      tasks: kws35 insect har wisdm, seeds 0 to 2
All models and updates are trained with these inputs. The coded subspace update and its prepared version
choose among the same code lengths.
"""

import os, sys, numpy as np

ds, seed = sys.argv[1], int(sys.argv[2])
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SOURCE = os.path.join(os.environ.get('HOLO_DATA', os.path.join(ROOT, 'data')), '')
KNOWN = SOURCE + 'known/'
os.makedirs(KNOWN + 'arrays', exist_ok=True)
if not os.path.exists(KNOWN + f'arrays/{ds}.npz'):
    z = dict(np.load(SOURCE + f'arrays/{ds}.npz'))
    k = ~np.isin(z['b'], z['new'])
    m, s = z['a'][k].mean((0, 2), keepdims=True), z['a'][k].std((0, 2), keepdims=True)
    print(
        ds,
        'means shift by at most %.3f, scales change by at most %.3f' % (np.abs(m).max(), np.abs(s - 1).max()),
        flush=True,
    )
    for q in ('a0', 'a', 'c'):
        z[q] = ((z[q] - m) / s).astype(np.float32)
    f = KNOWN + f'arrays/{ds}_{os.getpid()}_part.npz'
    np.savez(f, **z)
    os.replace(f, KNOWN + f'arrays/{ds}.npz')
os.environ['HOLO_DATA'] = KNOWN  # core.py reads the folder when it is imported
from run_studies import *

RESULTS = os.path.join(ROOT, 'results', 'known', '')


def main():
    os.makedirs(RESULTS, exist_ok=True)
    f = RESULTS + f'known_{ds}_{seed}.json'
    if os.path.exists(f):
        return
    t = Task(ds, seed)
    out = result(t)
    print('==', ds, seed, flush=True)
    coded(t, out, 'Subspace + code', LENGTHS)
    q, code = firmware(t)
    record(q, out, 'ENCORE', Encore(q, code).fit().dec)
    coded(prepare(t), out, 'Prepared, subspace + code', LENGTHS)
    json.dump(out, open(f, 'w'))


if __name__ == '__main__':
    main()
