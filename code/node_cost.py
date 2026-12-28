"""Cost for a node and delivery times (Table S-II and Sections S-II and S-IV), computed from the layer sizes
and the LoRa airtime. usage: python node_cost.py"""

from analyze import *

WIDTH, RANK_OUT, RANK_IN, RANK_CLASSIFIER, M = 24, 24, 32, 48, 92
#           channels, length, classes, kernel and stride of the first layer
INPUT = dict(
    kws35=(40, 49, 35, 7, 2),
    reloc=(6, 125, 19, 7, 2),
    insect=(80, 29, 10, 5, 1),
    bearing=(1, 1024, 10, 64, 8),
    har=(9, 128, 6, 7, 2),
    mhealth=(6, 128, 12, 7, 2),
    wisdm=(3, 128, 18, 7, 2),
)


def cost(task, k=N):
    """Operations of a rebuild from k packets and of a classification."""
    C, L, classes, kernel, stride = INPUT[task]
    w = WIDTH
    conv = [(w, C * kernel), (2 * w, 5 * w), (2 * w, 10 * w)]
    L1 = (L + 2 * (kernel // 2) - kernel) // stride + 1
    L2 = (L1 - 1) // 2 + 1
    L3 = (L2 - 1) // 2 + 1
    classification = sum(o * i * n for (o, i), n in zip(conv, (L1, L2, L3))) + classes * 8 * w
    d, product = 15 * w + classes, 0  # biases and normalization parameters are changed directly
    for o, i in conv:  # U C V^T in the cheaper order
        ro, ri = min(o, RANK_OUT), min(i, RANK_IN)
        d += ro * ri
        product += min(ro * ri * i + o * ro * i, o * ro * ri + o * ri * i)
    d += classes * RANK_CLASSIFIER
    product += classes * RANK_CLASSIFIER * 8 * w
    # H Lambda H^T, its inverse, and the product with Lambda H^T
    system = k * (k + 1) // 2 * N + k**3 // 2 + N * k * k
    table = N * k * M
    # rows of the table; additions and two scalings for each coordinate
    coordinates = N * d + 2 * d
    return d, system + table + coordinates + product, classification


if __name__ == '__main__':
    print('operations of one rebuild from 40 packets and of one classification, in millions')
    for t in INPUT:
        d, r, c = cost(t)
        print(
            '%-22s d %4d  rebuild %.2f  classification %.2f  ratio %.1f'
            % (NAME[t], d, r / 1e6, c / 1e6, r / c)
        )
    d = max(cost(t)[0] for t in INPUT)
    print(
        'working memory: packets %.1f kB, inverse %.1f kB, one row %.1f kB, coordinates %.1f kB'
        % (N * 48 / 1e3, 4 * N * N / 1e3, 4 * M / 1e3, 2 * d / 1e3)
    )
    a = airtime(12, 64)
    e = 4.6e-3 * 3.3
    print(
        'spreading factor 12: %.2f s per frame, one frame every %.0f s with a duty cycle of 1%%, 40 frames in %.1f h (10%%: %.0f min)'
        % (a, a / 0.01, 40 * a / 0.01 / 3600, 40 * a / 0.1 / 60)
    )
    print(
        'energy: %.0f mJ per frame, %.1f J for 40 slots, %.0f J for 677 packets with a reception rate of 0.246 (%.0f frames); receiver always active: %.0f J (1%%), %.0f J (10%%)'
        % (1e3 * e * a, 40 * e * a, e * a * 677 / 0.246, 677 / 0.246, 40 * a / 0.01 * e, 40 * a / 0.1 * e)
    )
    for p in (0.246, 0.47):
        print(
            'reception rate %.3f, duty cycle 1%%: first packet after %.0f min on average, 677 packets after %.0f h (%.1f days)'
            % (p, a / 0.01 / p / 60, 677 * a / 0.01 / p / 3600, 677 * a / 0.01 / p / 86400)
        )
