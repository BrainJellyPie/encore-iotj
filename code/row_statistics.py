"""Rows of the coefficient table (Section S-I): recovered share of each row against the number of packets,
and the size and correlation of the learned rows.
usage: python row_statistics.py      after run_main.py encore for the design tasks; writes results/rows.json
"""

import json
from run_main import *
from analyze import TASKS

DRAWS = 1000  # random packet sets for each number of packets


def recovered_shares():
    """r_j for 1 to 40 packets: diagonal of A^T (A A^T + lambda I)^-1 A with A = H_S Lambda^(1/2), averaged
    over random packet sets."""
    H = frame(N, ROWS, 5).double()
    s = torch.arange(1, ROWS + 1).double() ** (-ALPHA / 2)
    H = H * s / s.pow(2).sum().sqrt()
    lam = (2.7 / 7) ** 2 / 12
    rng = np.random.default_rng(0)
    R = np.zeros((N, ROWS))
    for k in range(1, N + 1):
        for _ in range(DRAWS):
            A = H[torch.tensor(rng.choice(N, k, replace=False))]
            R[k - 1] += (A * torch.linalg.solve(A @ A.T + lam * torch.eye(k, dtype=torch.double), A)).sum(
                0
            ).numpy() / DRAWS
    return R


if __name__ == '__main__':
    R = recovered_shares()
    json.dump(dict(share=R.tolist()), open(RESULTS + 'rows.json', 'w'))
    print(
        'rows with a recovered share above one half',
        {k: int((R[k - 1] > 0.5).sum()) for k in (1, 4, 8, 16, 40)},
    )
    T = {
        d: [torch.load(CACHE + f'update_{d}_{s}.pt', weights_only=True)['M'].numpy() for s in range(5)]
        for d in TASKS
    }
    off = ~np.eye(ROWS, dtype=bool)
    j = np.log(np.arange(1, ROWS + 1))
    print(
        'mean absolute correlation between two learned rows %.2f, for independent rows of the same length %.2f'
        % (
            np.mean([np.abs(np.corrcoef(M)[off]).mean() for v in T.values() for M in v]),
            np.sqrt(2 / np.pi / 92),
        )
    )
    print(
        'exponent of the mean square of a row, nominal variance included',
        {
            d: round(
                -np.polyfit(
                    j, np.log(np.mean([(M**2).mean(1) for M in v], 0) * np.arange(1, ROWS + 1) ** -ALPHA), 1
                )[0],
                1,
            )
            for d, v in T.items()
        },
    )
