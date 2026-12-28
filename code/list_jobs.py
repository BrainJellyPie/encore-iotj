"""Prints the commands of all experiments, one per line, for runall.sh.
usage: python list_jobs.py main | studies | known      in this order, because the studies read results of
the main comparison
"""

import sys

DESIGN, NEW = ['kws35', 'reloc', 'insect', 'bearing', 'har'], ['mhealth', 'wisdm']
# number of random seeds of each task
ALL = {**{d: 5 for d in DESIGN}, **{d: 3 for d in NEW}}
TWO = {'kws35': 3, 'reloc': 3}
WORDS = {'kws35': 3}
STUDIES = {
    'prepared': ALL,
    'without_l0': {'reloc': 5, 'mhealth': 3},
    'rehearsed_40': {d: 3 for d in DESIGN},
    'untrained_decoder': TWO,
    'principal_directions': TWO,
    'model_only': TWO,
    'decoder_only': TWO,
    'longer_training': TWO,
    'packet_design': TWO,
    'invented_changes': {'kws35': 2},
    'both_kinds': {'reloc': 3, 'har': 3, 'wisdm': 3},
    'other_kind': {'reloc': 2},
    'decoded_blocks': {'reloc': 2, 'kws35': 2, 'har': 2},
    'packet_size': WORDS,
    'network_size': WORDS,
    'prepared_wide': WORDS,
    'fewer_words': WORDS,
    'one_byte': {d: 3 for d in ALL},
    'class_recall': {'kws35': 1},
}


def jobs(part):
    if part == 'main':
        return [
            f'python run_main.py {g} {d} {s}'
            for g in ('subspace', 'compared', 'encore')
            for d, n in ALL.items()
            for s in range(n)
        ]
    if part == 'studies':
        return [
            f'python run_studies.py {k} {d} {s}'
            for k, v in STUDIES.items()
            for d, n in v.items()
            for s in range(n)
        ]
    if part == 'known':
        return [
            f'python run_known_statistics.py {d} {s}'
            for d in ('kws35', 'insect', 'har', 'wisdm')
            for s in range(3)
        ]
    raise SystemExit(__doc__)


if __name__ == '__main__':
    print('\n'.join(jobs(sys.argv[1] if len(sys.argv) > 1 else '')))
