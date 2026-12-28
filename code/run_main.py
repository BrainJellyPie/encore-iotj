"""Main comparison (Figs. 3, 4, and 6(a) and (b), Table II, and Tables S-IV to S-XII). One result file for
each group, task, and seed; existing files are skipped.
usage: python run_main.py GROUP TASK SEED
groups: compared   the compared methods except those in a random subspace
        subspace   coded subspace update, priority encoding, random subspace without code,
                   and packets of ENCORE without rehearsal
        encore     rehearsal, ENCORE, and the rehearsed update behind an ideal erasure code
tasks:  kws35 reloc insect bearing har (seeds 0 to 4), mhealth wisdm (seeds 0 to 2)"""

import sys, time, json
from rehearse import *
import baselines as BL

RESULTS = os.path.join(ROOT, 'results', '')
# exponent of the nominal variances and rows of the coefficient table, the same for all tasks
ALPHA, ROWS = 3.0, 40
# code lengths of the coded subspace update; the length is selected later with validation data
LENGTHS = (1, 2, 4, 8, 16)
# (packets needed, coefficients per packet) of each layer
PET = {
    'PET 2 layers': [(1, 46), (4, 46)],
    'PET 2 layers, wide': [(4, 46), (16, 46)],
    'PET 3 layers': [(1, 32), (3, 30), (8, 30)],
    'PET 5 layers': [(1, 19), (2, 19), (4, 18), (8, 18), (16, 18)],
}


def result(t, **more):  # head of a result file
    return dict(
        task=t.ds,
        seed=t.seed,
        ks=KS,
        D=t.D,
        n_full=t.n_full,
        base=t.b_t,
        base_v=t.b_v,
        full=t.f_t,
        full_v=t.f_v,
        methods={},
        bases={},
        **more,
    )


def record(t, out, name, dec=None, by_count=False, draws=6, evalf=None):
    """Accuracy for each packet count, on validation (val) and test data (test). bases: accuracy of the
    deployed model that the method starts from."""
    a = time.time()
    V, T = curve(t, dec, by_count=by_count, draws=draws, evalf=evalf)
    s = summarize(t, V, T)
    out['methods'][name] = dict(val=V, test=T, **s)
    out['bases'][name] = (t.b_t, t.b_v)
    print(
        '%-60s mean accuracy over packet counts %.4f (%.0f s)' % (name, s['auc'], time.time() - a), flush=True
    )


def firmware(
    t, tasks=None, T=64, m=92, alpha=ALPHA, mixed=True, losses=True, model=True, l0=True, steps=10000, tag=''
):
    """Rehearsal. Its result is kept in the cache folder, because several experiments use it. Returns the
    task with the rehearsed deployed model, and the code."""
    f = (
        CACHE
        + f'rehearsed_{t.ds}_{t.seed}_{t.w}_{T}_{m}_{alpha:g}{"" if mixed else "_separate"}{"" if losses else "_nolosses"}{"" if model else "_decoder"}{"" if l0 else "_no0"}{tag}.pt'
    )
    code = Code(Decoder(t), K=ROWS, alpha=alpha, m=m, mixed=mixed)
    if os.path.exists(f):
        code.load(torch.load(f, weights_only=True))
    else:
        rehearse(t, code, tasks or PseudoTasks(t, T), steps=steps, losses=losses, model=model, l0=l0)
        save(code.state(), f)
    return rehearsed_task(t, code.th), code


def real_update(q, code):  # ENCORE for the real change; the packets are kept in the cache folder
    f = CACHE + f'update_{q.ds}_{q.seed}.pt'
    o = Encore(q, code)
    if os.path.exists(f):
        z = torch.load(f, weights_only=True)
        o.M.data = z['M']
        o.C = z['C']
    else:
        o.fit()
        save(dict(M=o.M.detach(), C=o.C), f)
    return o


def original_task(t, v):  # accuracy of the weights v for the original classes or the original sensor position
    if not len(t.new):
        z = np.load(DATA + f'arrays/{t.ds}_own.npz')
        X, Y = torch.tensor(z['X']), torch.tensor(z['y']).long()
    else:
        m = ~torch.isin(t.yt_all, torch.tensor(t.new))
        X, Y = t.Xt_all[m], t.yt_all[m]
    return float(torch.cat([t.fwd(v, x).argmax(1) for x in X.split(1000)]).eq(Y).float().mean())


def main(group, ds, seed):
    os.makedirs(RESULTS, exist_ok=True)
    f = RESULTS + f'{group}_{ds}_{seed}.json'
    if os.path.exists(f):
        return
    t = Task(ds, seed)
    out = result(t)
    print(
        f'== {group} {ds} {seed}: outdated model {t.b_t:.3f}, full training {t.f_t:.3f}, {t.D} weights',
        flush=True,
    )
    if group == 'compared':
        record(t, out, 'Weight changes', BL.weight_changes(t))
        record(t, out, 'EDEN', BL.eden(t), draws=4)
        record(t, out, 'DPU', BL.dpu(t))
        record(t, out, 'LoRA', BL.lora(t, 'plain')[0])
        record(t, out, 'LoRA, trained with losses', BL.lora(t, 'losses')[0])
        record(t, out, 'P2U', BL.p2u(t))
        record(t, out, 'FHDnn', evalf=BL.fhdnn(t))
        record(t, out, 'Classifier', BL.classifier(t))
        if len(t.new):
            record(t, out, 'Classifier, new rows', BL.classifier_new_rows(t))
        for K in (4, 8, 16):
            record(t, out, f'DPU + code K={K}', BL.dpu(t, K), True)
        for n, g in (('LoRA', lambda: BL.lora(t, 'coded')), ('TinyTL', lambda: BL.tinytl(t))):
            dec, K = g()
            record(t, out, f'{n} + code K={K}', dec, True)
    if group == 'subspace':
        record(t, out, 'Random subspace', BL.subspace_uncoded(t))
        for K in LENGTHS:
            record(t, out, f'Subspace + code K={K}', Layered(t, [(K, 92)], bits=4).fit().dec, True)
        for n, lv in PET.items():
            record(t, out, n, Layered(t, lv, bits=4).fit().dec, True)
        record(t, out, 'Packets of ENCORE, no rehearsal', MixedPackets(t, ROWS, 92, 4, ALPHA).fit().dec)
    if group == 'encore':
        q, code = firmware(t)
        out.update(
            decoder=code.dec.flash,
            coordinates=code.dec.Dz,
            original=(original_task(t, t.t0), original_task(t, code.th)),
        )
        print('   original task: conventional %.3f, rehearsed %.3f' % out['original'], flush=True)
        record(q, out, 'ENCORE', real_update(q, code).dec)
        for K in LENGTHS[:4]:
            record(q, out, f'Rehearsed + code K={K}', RehearsedLayered(q, code, [(K, 92)]).fit().dec, True)
    json.dump(out, open(f, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
