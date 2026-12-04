#!/usr/bin/env python
"""Explore evidence pooling and selective escalation using the frozen historical predictions."""

import argparse
from collections import defaultdict
import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from sensdoc.data import BASELINE, DATA, LABELS, ROOT, SEEDS, STRATEGIES, file_sha, fingerprint, read_json, write_json
from sensdoc.scoring import PRIMARY_TRACK, scores, training_artifacts, verified_prediction, verify_frozen_selection

OUTPUT = ROOT/'outputs/baseline-analysis/evidence'
POOLERS = ('mean-logits','mean-probability','token-weighted','ordinal-max','smooth-2','smooth-4','smooth-8')
SEED = 250024
BUDGETS = (0., .05, .1, .2, .3, .5, 1.)


def decision_stage():
    spec = importlib.util.spec_from_file_location('policy_extension', ROOT/'scripts/2.4-oof-policy-learning.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_source():
    manifest = read_json(BASELINE/'experiment-manifest.json')
    plan = read_json(BASELINE/'evaluation-plan.json')
    jobs = {('/'.join((c['model'], c['context'])), c['seed']): job for job in manifest['jobs']
            if (c := job['config'])['dataset_protocol'] == 'clean'}
    return manifest, plan, jobs


def rows_for(job, plan, role):
    verify_frozen_selection(BASELINE, plan, job)
    path = BASELINE/job['relative_path']
    index = training_artifacts(path, job)
    selected = index['criteria'][PRIMARY_TRACK]
    c = job['config']
    ids = read_json(DATA/c['dataset_protocol']/'split-manifest.json')['partition_ids'][role]
    if role == 'validation':
        name = selected['predictions']
        expected = {'file': name, 'sha256': selected['predictions_sha256']}
    else:
        result = read_json(path/'test-report.json')['results'][PRIMARY_TRACK]
        name = result['predictions']
        expected = {'file': name, 'sha256': result['predictions_sha256']}
    rows = verified_prediction(path/name, expected, role=role, key=job['key'], ids=ids,
                               epoch=selected['epoch'], weights=selected['weights_sha256'])
    return rows


def metrics(truth, p, decisions=None):
    row = scores(truth, p, decisions=decisions)
    return dict(accuracy=row['accuracy'], macro_f1=row['macro']['f1'], qwk=row['qwk'], nll=row['nll'],
                ece=row['ece'], cost=row['mean_realized_cost'], ucr=row['ucr'], sucr=row['sucr'], ocr=row['ocr'])


def pool(row):
    chunks = row['chunk_predictions']
    logits = np.array([chunk['logits'] for chunk in chunks])
    masses = np.array([chunk['encoder_tokens'] for chunk in chunks])
    logp = logits-logsumexp(logits, axis=1, keepdims=True)
    probability = np.exp(logp)
    cumulatives = np.flip(np.cumsum(np.flip(probability, axis=1), axis=1), axis=1)[:,1:]
    max_cumulative = cumulatives.max(axis=0)
    return {'mean-logits': softmax(logits.mean(axis=0)), 'mean-probability': probability.mean(axis=0),
            'token-weighted': softmax(np.average(logits, axis=0, weights=masses)),
            'ordinal-max': -np.diff(max_cumulative, prepend=1., append=0.),
            **{f'smooth-{beta}': softmax((logsumexp(beta*logp, axis=0)-np.log(len(logp)))/beta)
               for beta in (2,4,8)}}, logits, probability


def descriptors(rows):
    return {name: np.array([r[field] for r in rows]) for name, field in (
        ('ids','doc_id'),('truth','true_label_id'),('family','group_id'),('language','language'),
        ('generator','generator'),('class','label'),('overlap','original_cross_test_group'),
        ('bert_reference','reference_bert_tokens'),('actual_tokens','original_encoder_tokens'),
        ('visible_source','covered_source_tokens'),('chunk_count','chunk_count'))}


def frozen_thresholds(rows, names, policies):
    d = descriptors(rows[0])
    if any(not np.array_equal(descriptors(run)['ids'], d['ids']) for run in rows[1:]):
        raise ValueError('Historical selection validation IDs differ')
    p0, p1 = [np.array([r['logits'] for r in run]) for run in rows]
    temps = [policies.temperature(p,d['truth']) for p in (p0,p1)]
    p = softmax(p0/temps[0], axis=1)
    action = policies.decision(p, 'risk')
    random = np.array([int(fingerprint([SEED,str(i)])[:12],16)/16**12 for i in d['ids']])
    signals = {signal: policies.signal(signal,p,action,d['bert_reference'],random) for signal in policies.SIGNALS}
    return dict(models=names, temperatures=temps,
                thresholds={name: {str(n): policies.threshold(values, n) for n in BUDGETS}
                            for name, values in signals.items()})


def fit(output):
    manifest, plan, jobs = load_source()
    opts, gates = {}, {}
    actions = ('bert/truncated','mmbert/full-context')
    policies = decision_stage()
    for (name, seed),job in jobs.items():
        if job['config']['context'] not in STRATEGIES:
            continue
        rows = rows_for(job, plan, 'validation')
        probabilities = [pool(row)[0] for row in rows]
        truth = descriptors(rows)['truth']
        measurements = {kind: metrics(truth, np.stack([r[kind] for r in probabilities])) for kind in POOLERS}
        opts[f'{name}/{seed}'] = dict(selected=min(POOLERS,key=lambda k: (measurements[k]['nll'],k)),
                                     validation=measurements)
    for seed in SEEDS:
        gates[str(seed)] = frozen_thresholds([rows_for(jobs[name,seed],plan,'validation') for name in actions],
                                            actions,policies)
    receipt = dict(manifest=fingerprint(manifest), evaluation_plan=fingerprint(plan),
                   implementation=file_sha(Path(__file__)), fitted_on='checkpoint-selection-validation',
                   selected_poolers=opts, gates=gates)
    file = output/'freeze.json'
    if file.exists() and read_json(file) != receipt:
        raise ValueError('Incompatible historical diagnostic freeze')
    if not file.exists():
        write_json(file, receipt, compact=True)
    print(f'Frozen {len(opts)} historical validation-selected pooling rules and three descriptive gates.')


def group_diagnostics(d, probability):
    variables = {field: d[field] for field in ('language','generator','class','overlap','chunk_count')}
    variables['chunk_count'] = np.select([d['chunk_count'] == 1,d['chunk_count'] <= 4], ['1','2–4'],default='5+')
    variables['source_reference_tokens'] = np.select(
        [d['bert_reference'] <= 512,d['bert_reference'] <= 1024],['≤512','513–1,024'],default='>1,024')
    variables['actual_encoder_tokens'] = np.select(
        [d['actual_tokens'] <= 512,d['actual_tokens'] <= 1024],['≤512','513–1,024'],default='>1,024')
    variables['visible_source_tokens'] = np.select(
        [d['visible_source'] <= 510,d['visible_source'] <= 1022],['≤510','511–1,022'],default='>1,022')
    entries = []
    for field, labels in variables.items():
        for label in np.unique(labels):
            mask = labels == label
            entries.append(dict(field=field, cohort=str(label), documents=int(mask.sum()),
                                families=len(np.unique(d['family'][mask])),
                                **metrics(d['truth'][mask], probability[mask])))
    return entries


def evidence(rows):
    by_pool = defaultdict(list)
    for r in rows:
        predictions, logits, p = pool(r)
        for key, value in predictions.items():
            by_pool[key].append(value)
        maximum = float(p[:, -1].max())
        model = float(predictions['mean-logits'][-1])
        arg = int(p[:, -1].argmax())
        if len(p) > 1:
            removed = softmax(np.delete(logits,arg,axis=0).mean(axis=0))[-1]
            duplicate = softmax(np.vstack((logits,logits[arg])).mean(axis=0))[-1]
        else:
            removed, duplicate = model, model
        if not np.allclose(softmax(logits[::-1].mean(axis=0)), predictions['mean-logits'], atol=1e-12):
            raise ValueError('Historical arithmetic pooling differs after numerical reversal')
        by_pool['_gaps'].append([maximum, model, removed, duplicate, float(p[0,-1]), float(p[-1,-1]), len(p)])
    return dict(by_pool)


def bootstrap_cost(truth, reference, alternate, groups):
    d = decision_stage().COST
    value = d[truth,alternate]-d[truth,reference]
    names, indices = np.unique(groups, return_inverse=True)
    sums = np.bincount(indices,weights=value)
    counts = np.bincount(indices)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(names),size=(2000,len(names)))
    dist = sums[sample].sum(1)/counts[sample].sum(1)
    return np.percentile(dist,[2.5,97.5]).tolist()


def escalation(gate, rows, policies):
    d = descriptors(rows[0])
    if any(not np.array_equal(descriptors(run)['ids'],d['ids']) for run in rows[1:]):
        raise ValueError('Test IDs differ across fixed historical models')
    p0,p1 = [softmax(np.array([r['logits'] for r in run])/t,axis=1)
             for run,t in zip(rows,gate['temperatures'])]
    y = d['truth']
    action = policies.decision(p0,'risk')
    random = np.array([int(fingerprint([SEED,str(key)])[:12],16)/16**12 for key in d['ids']])
    by_rate = []
    for signal, cuts in gate['thresholds'].items():
        values = policies.signal(signal,p0,action,d['bert_reference'],random)
        for fraction in BUDGETS:
            cut = cuts[str(fraction)]
            take = np.ones(len(y),bool) if fraction == 1 else np.zeros(len(y),bool) if fraction == 0 else values >= cut
            p = p0.copy()
            p[take] = (p0[take]+p1[take])/2
            alternative = policies.decision(p,'risk')
            perfect = np.where(take,y,action)
            by_rate.append(dict(signal=signal, budget=fraction, threshold=cut, actual_fraction=float(take.mean()),
                                **metrics(y,p,alternative), selected_base_cost=float(policies.COST[y[take],action[take]].mean())
                                if take.any() else None,
                                perfect_correction_cost=float(policies.COST[y,perfect].mean()),
                                rescues=int(((action!=y)&(alternative==y)).sum()),
                                harms=int(((action==y)&(alternative!=y)).sum())))
    return by_rate


def evaluate(output):
    manifest, plan, jobs = load_source()
    freeze_path = output/'freeze.json'
    receipt = read_json(freeze_path)
    if (receipt['manifest'] != fingerprint(manifest) or receipt['evaluation_plan'] != fingerprint(plan)
            or receipt['implementation'] != file_sha(Path(__file__))):
        raise ValueError('Historical evidence transfer requires the exact validation-only freeze')
    runs, gates = [], []
    policies = decision_stage()
    for (name, seed),job in jobs.items():
        rows = rows_for(job, plan, 'test')
        d = descriptors(rows)
        base = np.array([r['probabilities'] for r in rows])
        result = dict(configuration=name, seed=seed, strata=group_diagnostics(d, base))
        if job['config']['context'] in STRATEGIES:
            found = evidence(rows)
            raw = np.array(found.pop('_gaps'))
            hist, _, _ = np.histogram2d(raw[:,0],raw[:,1],bins=np.linspace(0,1,16))
            kind = receipt['selected_poolers'][f'{name}/{seed}']['selected']
            p = np.array(found[kind])
            result.update(pooling={method: metrics(d['truth'],np.array(q)) for method,q in found.items()},
                          validation_pick=kind, test_cost_ci=bootstrap_cost(
                              d['truth'],base.argmax(1),p.argmax(1),d['family']), restricted_grid=hist.astype(int).tolist(),
                          evidence_groups=[dict(label=label, documents=int(take.sum()),
                                                mean_max_minus_doc=float(np.mean(raw[take,0]-raw[take,1])),
                                                fraction_doc_higher=float(np.mean(raw[take,1]>raw[take,0]+1e-7)),
                                                removal_delta=float(np.mean(raw[take,2]-raw[take,1])),
                                                duplication_delta=float(np.mean(raw[take,3]-raw[take,1])))
                                           for label,take in [('1',raw[:,6]==1),('2–4',(raw[:,6]>=2)&(raw[:,6]<=4)),
                                                              ('5+',raw[:,6]>=5)] if take.any()])
        runs.append(result)
    for seed, gate in receipt['gates'].items():
        gates.extend({'seed':int(seed),**row} for row in
                     escalation(gate,[rows_for(jobs[name,int(seed)],plan,'test') for name in gate['models']],policies))
    write_json(output/'historical-evidence.json',dict(freeze_sha256=file_sha(freeze_path),seed_order=list(SEEDS),
               runs=runs,gates=gates,interpretation='Historical post-hoc diagnostics. Predictions already selected on validation.'),
               compact=True)
    print(f'Wrote aggregate historical evidence for {len(runs)} clean runs without rerunning training.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('fit','evaluate'))
    parser.add_argument('--output-root',type=Path,default=OUTPUT)
    args = parser.parse_args()
    (fit if args.action == 'fit' else evaluate)(args.output_root)


if __name__ == '__main__':
    main()
