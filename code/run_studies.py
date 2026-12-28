"""Additional studies. One result file for each study, task, and seed; existing files are skipped.
usage: python run_studies.py STUDY TASK SEED      list_jobs.py names the tasks and seeds of each study
controls (Fig. 2(b)):        prepared untrained_decoder principal_directions model_only decoder_only
longer_training
invented changes (Fig. 2):   invented_changes both_kinds other_kind without_l0
packets (Section S-VI):      packet_design rehearsed_40 decoded_blocks
conditions (Fig. 5):         packet_size network_size prepared_wide fewer_words
node (Section S-II):         one_byte
classes (Fig. S1):           class_recall"""

from run_main import *
from prepared import *

RESULTS = os.path.join(ROOT, 'results', 'studies', '')


def coded(
    t, out, name, lengths, m=92
):  # updates of the task t in a random subspace, one for each code length
    for K in lengths:
        record(t, out, f'{name} K={K}', Layered(t, [(K, m)], bits=4).fit().dec, True)


def same_packets(t):  # a random subspace with the packets of ENCORE
    return MixedPackets(t, ROWS, 92, 4, ALPHA).fit().dec


def restrict(t, words):  # the same task when only some of the reserved classes arrive
    q = copy.copy(t)
    gone = torch.tensor([c for c in map(int, t.new) if c not in words])
    k = lambda y: ~torch.isin(y, gone)
    q.Xa, q.ya = t.Xa[k(t.ya)], t.ya[k(t.ya)]
    q.Xv, q.yv = t.Xv[k(t.yv)], t.yv[k(t.yv)]
    q.Xt_all, q.yt_all = t.Xt_all[k(t.yt_all)], t.yt_all[k(t.yt_all)]
    p = torch.randperm(len(q.Xt_all), generator=torch.Generator().manual_seed(7))[:2000]
    q.Xt, q.yt = q.Xt_all[p], q.yt_all[p]
    q.tF = q.fit_full(q.t0, q.Xa, q.ya, 3000, torch.Generator().manual_seed(77 + t.seed))
    with torch.no_grad():
        q.Ta = torch.cat([q.fwd(q.tF, x) for x in q.Xa.split(512)])
    q.b_v, q.b_t, q.f_v, q.f_t = q.acc(q.t0, 'v'), q.acc(q.t0, 't'), q.acc(q.tF, 'v'), q.acc(q.tF, 't')
    return q


def prepare(t):  # the task with the prepared model; kept in the cache folder
    f = CACHE + f'prepared_{t.ds}_{t.seed}_{t.w}.pt'
    if not os.path.exists(f):
        save(prepared_model(t, PseudoTasks(t, 64)), f)
    return rehearsed_task(t, torch.load(f, weights_only=True))


# controls: what is prepared before deployment
def prepared(t, out):
    q = prepare(t)
    out['original'] = original_task(t, q.t0)
    coded(q, out, 'Prepared, subspace + code', (1, 2, 4, 8))
    if t.ds in ('kws35', 'reloc') and t.seed < 3:
        record(q, out, 'Prepared, packets of ENCORE', same_packets(q))


def untrained_decoder(t, out):
    code = Code(Decoder(t).freeze(), K=ROWS, alpha=ALPHA)
    record(t, out, 'Untrained decoder', Encore(t, code, free_gain=True).fit().dec)


def principal_directions_study(t, out):
    code = Code(principal_directions(t, PseudoTasks(t, 64)), K=ROWS, alpha=ALPHA)
    record(t, out, 'Principal directions', Encore(t, code, free_gain=True).fit().dec)


def model_only(t, out):
    q, _ = firmware(t)
    record(q, out, 'Only model rehearsed', same_packets(q))


def decoder_only(t, out):
    q, code = firmware(t, model=False)
    record(q, out, 'Only decoder rehearsed', Encore(q, code).fit().dec)


def longer_training_study(t, out):
    q = rehearsed_task(t, longer_training(t))
    out['original'] = original_task(t, q.t0)
    coded(q, out, 'Longer training, subspace + code', (1, 2, 4, 8))


# invented changes: their number and their kind
def invented_changes(t, out):
    for T in (1, 8):
        q, code = firmware(t, T=T)
        record(q, out, f'ENCORE, {T} invented', Encore(q, code).fit().dec)


def both_kinds(t, out):
    q, code = firmware(t, tasks=BothKinds(t), tag='_both')
    record(q, out, 'ENCORE, both kinds', Encore(q, code).fit().dec)


def other_kind(t, out):
    q, code = firmware(t, tasks=OtherKind(t), tag='_other')
    record(q, out, 'ENCORE, other kind', Encore(q, code).fit().dec)


def without_l0(t, out):
    q, code = firmware(t, l0=False)
    record(q, out, 'ENCORE without L0', Encore(q, code).fit().dec)


# packets; all versions of the packet design are rehearsed without the term L0
def packet_design(t, out):
    for n, kw in (
        ('No losses in rehearsal', dict(losses=False)),
        ('One row per packet', dict(mixed=False, alpha=0.0)),
        ('Equal variances', dict(alpha=0.0)),
    )[: 3 if t.seed == 0 else 2]:
        q, code = firmware(t, l0=False, **kw)
        record(q, out, n, Encore(q, code).fit().dec)


def rehearsed_40(t, out):
    q, code = firmware(t)
    record(q, out, 'Rehearsed + code K=40', RehearsedLayered(q, code, [(40, 92)]).fit().dec, True)


def decoded_blocks(
    t, out
):  # decodes the packets that measured blocks delivered and compares with the accuracy predicted from their number
    from analyze import fleet

    B = fleet()['cum']
    E = json.load(open(os.path.join(ROOT, 'results', f'encore_{t.ds}_{t.seed}.json')))
    q, code = firmware(t)
    o = real_update(q, code)
    rng = np.random.default_rng(t.seed)
    y = np.r_[q.b_t, [np.mean(v) for v in E['methods']['ENCORE']['test']]]
    decoded, count = [], []
    while len(decoded) < 400:
        c = B[rng.integers(len(B))]
        c = c[rng.integers(len(c))]
        S = np.nonzero(np.diff(np.r_[0, c]) > 0)[0]
        if len(S):
            decoded.append(t.acc(o.dec(S)))
            count.append(len(S))
    out.update(
        decoded=decoded, count=count, predicted=np.interp(count, np.r_[0, KS], y).tolist(), before=q.b_t
    )
    print('   decoded %.4f, predicted %.4f' % (np.mean(decoded), np.mean(out['predicted'])), flush=True)


# conditions: packet size, network size, arriving classes
def packet_size(
    t, out
):  # seeds 1 and 2 use the two code lengths that are relevant for the selection with seed 0
    for b, lengths in (
        (11, (2, 4, 8, 16) if t.seed == 0 else (8, 16)),
        (115, (1, 2, 4) if t.seed == 0 else (2, 4)),
    ):
        m = (b - HDR) * 2
        q, code = firmware(t, m=m)
        record(q, out, f'ENCORE, {b} bytes', Encore(q, code).fit().dec)
        coded(t, out, f'{b} bytes, subspace + code', lengths, m)


def network_size(_, out, ds, seed):
    for w, lengths in ((16, (2, 4, 8) if seed == 0 else (4, 8)), (48, (2, 4, 8))):
        t = Task(ds, seed, w=w)
        q, code = firmware(t)
        out.setdefault('weights', {})[w] = t.D
        record(q, out, f'ENCORE, width {w}', Encore(q, code).fit().dec)
        coded(t, out, f'width {w}, subspace + code', lengths)


def prepared_wide(_, out, ds, seed):
    q = prepare(Task(ds, seed, w=48))
    coded(q, out, 'Prepared, subspace + code', (2, 4, 8))


def fewer_words(t, out):
    p = prepare(t)
    for n in (2, 5):
        r = restrict(t, set(np.random.default_rng(t.seed).permutation(t.new)[:n].tolist()))
        _, code = firmware(t)
        q = rehearsed_task(r, code.th)
        out[f'words {n}'] = dict(base=r.b_t, base_v=r.b_v, full=r.f_t, full_v=r.f_v)
        record(q, out, f'ENCORE, {n} words', Encore(q, code).fit().dec)
        coded(r, out, f'{n} words, subspace + code', (1, 2, 4, 8))
        coded(rehearsed_task(r, p.t0), out, f'{n} words, prepared, subspace + code', (1, 2, 4, 8))


# node: decoder and rebuilt weights with one byte per value
def one_byte(t, out):
    q, code = firmware(t)
    o = real_update(q, code)
    record(q, out, 'Full precision', o.dec)
    with torch.no_grad():
        [p.copy_(q8(p.flatten(), 8).view_as(p)) for p in code.dec.P[:-1]]
        code.dec.P[-1].copy_(q8(code.dec.P[-1], 8))
        code.dec.freeze()

    def dec(S):
        v = o.dec(S)
        return torch.cat([q8(v[t.off[i] : t.off[i + 1]], 8) for i in range(t.nT)])

    record(q, out, 'One byte per value', dec)


def class_recall(t, out):  # recall of each class against the number of received packets
    q, code = firmware(t)
    o = real_update(q, code)
    rng = np.random.default_rng(5)
    X, Y = t.Xt_all, t.yt_all
    R = json.load(open(os.path.join(ROOT, 'results', f'subspace_{t.ds}_{t.seed}.json')))['methods']
    K = max(LENGTHS, key=lambda k: sum(R[f'Subspace + code K={k}'][q] for q in ('auc_v', 'roll_v')))
    f = Layered(t, [(K, 92)], bits=4).fit()

    def recall(v):
        p = torch.cat([t.fwd(v, x).argmax(1) for x in X.split(1000)])
        return [(p[Y == c] == c).float().mean().item() for c in range(t.NC)]

    ks = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40]
    with torch.no_grad():
        E = [
            (
                recall(q.t0)
                if k == 0
                else np.mean([recall(o.dec(rng.choice(N, k, replace=False))) for _ in range(6)], 0).tolist()
            )
            for k in ks
        ]
        C = [recall(f.dec(np.arange(k))) if k else recall(t.t0) for k in ks]
    out.update(k=ks, encore=E, coded=C, K=K, new=list(map(int, t.new)))


STUDIES = dict(
    prepared=prepared,
    untrained_decoder=untrained_decoder,
    principal_directions=principal_directions_study,
    model_only=model_only,
    decoder_only=decoder_only,
    longer_training=longer_training_study,
    invented_changes=invented_changes,
    both_kinds=both_kinds,
    other_kind=other_kind,
    without_l0=without_l0,
    packet_design=packet_design,
    rehearsed_40=rehearsed_40,
    decoded_blocks=decoded_blocks,
    packet_size=packet_size,
    network_size=network_size,
    prepared_wide=prepared_wide,
    fewer_words=fewer_words,
    one_byte=one_byte,
    class_recall=class_recall,
)


def main(study, ds, seed):
    os.makedirs(RESULTS, exist_ok=True)
    f = RESULTS + f'{study}_{ds}_{seed}.json'
    if os.path.exists(f):
        return
    print('==', study, ds, seed, flush=True)
    if study in ('network_size', 'prepared_wide'):
        out = dict(task=ds, seed=seed, ks=KS, methods={}, bases={})
        STUDIES[study](None, out, ds, seed)
    else:
        t = Task(ds, seed)
        out = result(t)
        STUDIES[study](t, out)
    json.dump(out, open(f, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
