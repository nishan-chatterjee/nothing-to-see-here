#!/usr/bin/env python
"""Select adaptive SensDoc policies with grouped out-of-fold predictions."""

import argparse
from collections import Counter
import gc
import importlib.util
import fcntl
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from sensdoc.data import BASELINE, LABELS, ROOT, file_sha, fingerprint, read_json, write_json
from sensdoc.scoring import CHECKPOINTS, COST, metric_values, scores, training_artifacts, verified_prediction

OOF = ROOT/'outputs/oof-policy-learning/3-fold-assessment'
HERE = Path(__file__)
COST = np.array(COST)
RANK = np.arange(len(LABELS))
SEED = 240424
BUDGETS = (0., .05, .1, .2, .3, .5, 1.)
SIGNALS = ('confidence', 'entropy', 'margin', 'risk', 'severe', 'predicted-class', 'length', 'random')
HISTORICAL = ('bert/llm-chunks/mean-logits', 'bert/truncated/mean-logits',
              'mmbert/full-context/mean-logits', 'bert/semantic-chunks/mean-logits', 'mmbert/truncated/mean-logits')
CALIBRATION = 'macro-f1'
FRONTIER_LIMIT = 8
OBJECTIVES = ('macro-f1', 'qwk', 'nll', 'cost', 'security-rates', 'ucr-constrained', 'sucr-constrained', 'compute')


# Encoder provenance, output quarantine and stable alignment

def encoder_stage():
    spec = importlib.util.spec_from_file_location('encoder_training', ROOT/'scripts/2.1-training-encoders.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configuration(job):
    config = job['config']
    return '/'.join(config[key] for key in ('model', 'context', 'aggregation'))


def verify_fixed(suite):
    count = encoder_stage().require_fixed_catalogue(suite)
    print(f'Fixed-split prerequisite complete: {count} ordered runs.')


def source_manifest(root, suite, explicit=None, *, fixture=False):
    stage = encoder_stage()
    choices = [explicit] if explicit else sorted(root.glob('encoder-catalogue-*.json'))
    complete = []
    for path in choices:
        manifest = stage.open_manifest(path)
        if (manifest.get('experiment_family') != 'oof-encoder' or manifest['suite'] != suite
                or manifest['fixture'] != fixture):
            continue
        jobs = manifest['jobs']
        keys = Counter(configuration(job) for job in jobs)
        if not fixture:
            expected = {'/'.join(parts[1:]) for parts in stage.catalogue(suite)}
            if keys.keys() != expected:
                continue
        if not keys or any(count != 4 for count in keys.values()):
            raise ValueError('Each OOF candidate requires three distinct folds and an assessment refit')
        if any({j['config']['partition'] for j in jobs if configuration(j) == name} !=
               {'fold-0', 'fold-1', 'fold-2', 'refit'} for name in keys):
            raise ValueError('OOF jobs do not cover the four required roles')
        _, ledger = stage.ledger_at(path.parent, manifest)
        if not all(all(result['state'] == 'complete' for result in states.values())
                   for states in ledger['runs'].values()):
            continue
        complete.append((path, manifest))
    if len(complete) != 1:
        raise RuntimeError(f'Expected exactly one completed, scope-matched OOF catalogue; found {len(complete)}. '
                           'Supply --manifest to identify a specific completed fixture or revision.')
    path, manifest = complete[0]
    plan_file = stage.control_directory(path.parent, manifest)/'evaluation-plan.json'
    plan = read_json(plan_file)
    if plan['manifest_sha256'] != fingerprint(manifest) or set(plan['runs']) != {j['run_id'] for j in manifest['jobs']}:
        raise ValueError('OOF catalogue lacks its complete evaluation freeze')
    return path.parent, manifest, plan


def read_predictions(path, manifest, plan, role):
    """Only open an artifact for the requested role."""
    parts = ('fold-0', 'fold-1', 'fold-2') if role == 'oof' else ('refit',)
    design = manifest['partition_design']
    declared = [doc_id for part in parts for doc_id in design[part][role]]
    logits, costs, checkpoints, descriptors = {}, {}, {}, None
    for name in sorted({configuration(job) for job in manifest['jobs']}):
        members = {j['config']['partition']: j for j in manifest['jobs'] if configuration(j) == name}
        rows_all, costs_all, membership = [], [], []
        checkpoints[name] = []
        for part in parts:
            job = members[part]
            out = path/job['relative_path']
            index = training_artifacts(out, job)
            if plan['runs'][job['run_id']]['index_sha256'] != file_sha(out/'checkpoint-index.json'):
                raise ValueError('Selected checkpoint index differs from the frozen OOF plan')
            item = index['criteria'][CALIBRATION]
            # Reading an OOF fit never loads the refit report, its metrics or its holdout labels.
            report = read_json(out/'test-report.json')
            result = report['prediction_roles'][role]['results'][CALIBRATION]
            if result['checkpoint_sha256'] != item['weights_sha256']:
                raise ValueError('OOF output did not use the specified selector')
            file = out/f'{role}-predictions-epoch-{item["epoch"]}.json'
            expected = {'file': result['predictions'], 'sha256': result['predictions_sha256']}
            rows = verified_prediction(file, expected, role=role, key=job['key'], ids=design[part][role],
                                       epoch=item['epoch'], weights=item['weights_sha256'])
            payload = read_json(file)
            if (payload['metadata']['partition'] != part or payload['metadata']['bundle'] != job['config']['bundle']
                    or payload['metadata']['partition_design_sha256'] != manifest['partition_source_sha256']):
                raise ValueError('Prediction membership lineage differs from its manifest')
            batch_cost = {b['index']: b['seconds']/b['documents'] for b in payload['batches']}
            costs_all.extend(batch_cost[row['batch_index']] for row in rows)
            rows_all.extend(rows)
            membership.extend([part]*len(rows))
            checkpoints[name].append(dict(partition=part, run_id=job['run_id'], selector=CALIBRATION,
                                          epoch=item['epoch'], sha256=item['weights_sha256']))
        current = ([r['doc_id'] for r in rows_all], [r['true_label_id'] for r in rows_all],
                   [r['group_id'] for r in rows_all], [r['reference_bert_tokens'] for r in rows_all],
                   [r['language'] for r in rows_all], membership)
        if current[0] != declared or descriptors is not None and current != descriptors:
            raise ValueError('OOF prediction set or family labels differ between configurations')
        descriptors = current
        logits[name] = np.array([r['logits'] for r in rows_all])
        costs[name] = np.array(costs_all)
    ids, truth, groups, lengths, language, fold = (np.array(value) for value in descriptors)
    return dict(logits=logits, costs=costs, truth=truth, ids=ids, groups=groups,
                lengths=lengths, language=language, fold=fold, checkpoints=checkpoints)


# Calibration, cost-sensitive decisions and small supervised models

def temperature(z, y):
    def nll(log_t):
        scaled = z/np.exp(log_t)
        return float(np.mean(logsumexp(scaled, axis=1)-scaled[np.arange(len(y)), y]))
    return float(np.exp(minimize_scalar(nll, bounds=(-2.3, 2.3), method='bounded').x))


def decision(p, rule, matrix=COST):
    return p.argmax(axis=1) if rule == 'argmax' else (p @ matrix).argmin(axis=1)


def soft_features(p, lengths=None):
    columns = [np.log(np.clip(p, 1e-8, 1))]
    if lengths is not None:
        columns.extend((np.log1p(lengths)[:, None], -np.sum(p*np.log(np.clip(p, 1e-8, 1)), axis=1)[:, None],
                        np.sort(p, axis=1)[:, -1:] - np.sort(p, axis=1)[:, -2:-1]))
    return np.concatenate(columns, axis=1)


def fusion_features(ps, lengths, enriched):
    matrices = [soft_features(p, lengths if enriched else None) for p in ps]
    if enriched:
        matrices.append(np.var(ps, axis=0))
    return np.concatenate(matrices, axis=1)


def fit_linear(x, y, *, regression=False):
    scaler = StandardScaler().fit(x)
    model = Ridge(alpha=20.) if regression else LogisticRegression(C=.25, max_iter=500)
    model.fit(scaler.transform(x), y)
    if not regression and list(model.classes_) != list(RANK):
        raise ValueError('Stacker training must include every class')
    return {'coef': model.coef_.tolist(), 'intercept': np.asarray(model.intercept_).tolist(),
            'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}


def linear(params, x):
    return ((x-params['mean'])/params['scale']) @ np.asarray(params['coef']).T + params['intercept']


def fit_simplex(ps, y):
    expected = ps[:, np.arange(len(y)), y]
    start = np.full(len(ps), 1/len(ps))
    def nll(w):
        return float(-np.log(np.maximum(w @ expected, 1e-10)).mean() + .03*np.sum((w-start)**2))
    result = minimize(nll, start, method='SLSQP', bounds=[(0, 1)]*len(ps),
                      constraints={'type': 'eq', 'fun': lambda w: w.sum()-1})
    if not result.success:
        raise RuntimeError(f'Simplex fusion did not converge: {result.message}')
    return (np.clip(result.x, 0, 1)/np.clip(result.x, 0, 1).sum()).tolist()


def signal(name, p, current, lengths, random):
    if name == 'confidence':
        return 1-p.max(axis=1)
    if name == 'entropy':
        return -np.sum(p*np.log(np.clip(p, 1e-8, 1)), axis=1)
    if name == 'margin':
        ordered = np.sort(p, axis=1)
        return ordered[:, -2]-ordered[:, -1]
    if name == 'risk':
        return np.sum(p*COST.T[current], axis=1)
    if name == 'severe':
        return np.sum(p * (RANK[None, :] >= current[:, None]+2), axis=1)
    if name == 'predicted-class':
        return current.astype(float)
    return np.log1p(lengths) if name == 'length' else random


def threshold(values, budget):
    ordered = np.sort(values)
    index = min(len(values)-1, max(0, int(np.ceil((1-budget)*len(values)))))
    return float(ordered[index])


def fusion(method, ps, params, lengths):
    averaged = ps.mean(axis=0)
    if method in ('uniform', 'vote'):
        return averaged
    if method == 'weighted':
        return np.einsum('m,mnc->nc', params, ps)
    return softmax(linear(params, fusion_features(ps, lengths, method == 'stack-features')), axis=1)


# Every sequential prediction comes through a charged provider.

def execute(spec, learned, provider, lengths, identifiers, per_call):
    n = len(identifiers)
    seen = np.zeros(n, dtype=int)
    billed = np.zeros(n, dtype=float)
    calls = {}
    all_rows = np.arange(n)
    random = (np.array([int(fingerprint([SEED, str(key)])[:12], 16)/16**12 for key in identifiers])
              if spec.get('signal') == 'random' else None)

    def obtain(name, row):
        if len(row) == 0:
            return np.empty((0, len(LABELS)))
        previous = calls.setdefault(name, np.zeros(n, dtype=bool))
        if previous[row].any():
            raise ValueError('A policy attempted to repeat a model call')
        previous[row] = True
        seen[row] += 1
        billed[row] += per_call[name][row]
        z = provider(name, row)
        return softmax(z/(learned['temperature'][name] if spec['calibrated'] else 1.), axis=1)

    order, kind, rule = spec['models'], spec['family'], spec['decision']
    if kind == 'context' and spec.get('direct'):
        long = lengths > spec['max_reference_tokens']
        p = np.empty((n,len(LABELS)))
        for name, mask in zip(order, (~long, long), strict=True):
            row = np.flatnonzero(mask)
            p[row] = obtain(name, row)
        actions = decision(p, rule)
        if np.max(seen) > spec['max_calls']:
            raise ValueError('Direct context selection exceeded the declared maximum calls')
        return dict(probability=p, actions=actions, initial=actions, calls=calls, call_count=seen,
                    amortised_seconds=billed)
    p = obtain(order[0], all_rows)
    initial = decision(p, rule)
    actions = initial.copy()
    if kind == 'individual':
        pass
    elif kind == 'static':
        ps = np.stack([p, *(obtain(name, all_rows) for name in order[1:])])
        p = fusion(spec['fusion'], ps, learned.get('fusion'), lengths)
        actions = decision(p, rule)
        if spec['fusion'] == 'vote':
            if rule != 'argmax':
                raise ValueError('A majority vote is an action, with probability ties only')
            counts = np.eye(len(LABELS))[ps.argmax(axis=-1)].sum(axis=0)
            actions = np.where(counts == counts.max(axis=1, keepdims=True), p, -1).argmax(axis=1)
    else:
        if kind == 'utility':
            state = soft_features(p, lengths)
            net = np.column_stack([linear(learned['utility'][name], state) -
                                   spec['lambda_cost_per_second']*learned['expected_seconds'][name]
                                   for name in order[1:]])
            chosen = np.where(net.max(axis=1) > 0, net.argmax(axis=1), -1)
        elif kind == 'context':
            chosen = np.where(lengths > spec['max_reference_tokens'], 0, -1)
        else:
            values = signal(spec['signal'], p, initial, lengths, random)
            fraction = spec['budget']
            if spec['gate'] == 'batch':
                chosen = np.full(n, -1, dtype=int)
                k = int(round(n*fraction))
                if k:
                    chosen[np.argsort(-values, kind='stable')[:k]] = 0
            else:
                chosen = np.where((fraction == 1) | ((fraction > 0) & (values >= learned['threshold'])), 0, -1)
        for i, name in enumerate(order[1:]):
            row = np.flatnonzero(chosen == i)
            if len(row):
                second = obtain(name, row)
                p[row] = (p[row]+second)/2
                actions[row] = decision(p[row], rule)
    if np.max(seen) > spec['max_calls']:
        raise ValueError('Execution exceeded the declared maximum calls')
    return dict(probability=p, actions=actions, initial=initial, calls=calls, call_count=seen,
                amortised_seconds=billed)


def fit_parameters(spec, data, training, temperatures, router_targets=None):
    order = spec['models']
    fit = {'temperature': {name: temperatures[name] for name in order}}
    truth, lengths = data['truth'][training], data['lengths'][training]
    if spec['family'] == 'static':
        ps = np.stack([softmax(data['logits'][name][training]/(temperatures[name] if spec['calibrated'] else 1.), axis=1)
                       for name in order])
        method = spec['fusion']
        if method == 'weighted':
            fit['fusion'] = fit_simplex(ps, truth)
        if method.startswith('stack'):
            fit['fusion'] = fit_linear(fusion_features(ps, lengths, method == 'stack-features'), truth)
    if spec['family'] == 'gate' and spec['gate'] == 'stream':
        first = softmax(data['logits'][order[0]][training]/temperatures[order[0]], axis=1)
        pseudo = (np.array([int(fingerprint([SEED, str(key)])[:12], 16)/16**12 for key in data['ids'][training]])
                  if spec['signal'] == 'random' else None)
        signals = signal(spec['signal'], first, decision(first, spec['decision']), lengths, pseudo)
        fit['threshold'] = threshold(signals, spec['budget'])
    if spec['family'] == 'utility':
        if router_targets is None:
            raise ValueError('Utility learning needs inner-cross-fitted probability targets')
        p = router_targets[order[0]]
        current = decision(p, spec['decision'])
        fit['utility'] = {}
        fit['expected_seconds'] = {}
        for name in order[1:]:
            after = decision((p+router_targets[name])/2, spec['decision'])
            improvement = COST[truth, current] - COST[truth, after]
            fit['utility'][name] = fit_linear(soft_features(p, lengths), improvement, regression=True)
            fit['expected_seconds'][name] = float(data['costs'][name][training].mean())
    return fit


def score_fast(truth, pred, posterior, calls, elapsed):
    sample_size = len(truth)
    cm = np.bincount(4*truth+pred, minlength=16).reshape(4,4)
    marginals = cm.sum(0)+cm.sum(1)
    rank_dist = (RANK[:, None]-RANK[None, :])**2
    expected = np.outer(cm.sum(1), cm.sum(0))/sample_size
    denominator = (expected*rank_dist).sum()
    delta = truth-pred
    weighted_rates = 2*(delta >= 1).mean() + 3*(delta >= 2).mean() + (delta <= -1).mean()
    return {'macro-f1': float((2*cm.diagonal()/np.maximum(marginals, 1)).mean()),
            'qwk': float(1-(cm*rank_dist).sum()/denominator) if denominator else 0.,
            'ucr': float((delta >= 1).mean()), 'sucr': float((delta >= 2).mean()), 'ocr': float((delta <= -1).mean()),
            'nll': float(-np.log(posterior[np.arange(sample_size), truth].clip(1e-10)).mean()),
            'cost': float(COST[truth,pred].mean()), 'normalised_cost': float(COST[truth,pred].mean()/27),
            'security-rates': float(weighted_rates),
            'seconds': float(elapsed.mean()), 'mean_calls': float(calls.mean())}


def folds_for(data):
    folds, truth = data['fold'], data['truth']
    entries = []
    for held in sorted(set(folds)):
        train, predict = np.flatnonzero(folds != held), np.flatnonzero(folds == held)
        if set(data['groups'][train]) & set(data['groups'][predict]):
            raise ValueError('OOF meta-development families cross folds')
        temps = {name: temperature(z[train], truth[train]) for name, z in data['logits'].items()}
        entries.append((train, predict, temps))
    return entries


def inner_calibrations(data, train, names):
    truth, folds = data['truth'], data['fold'][train]
    prepared = {}
    for name in names:
        z = data['logits'][name]
        p = np.empty((len(train),4))
        for held in np.unique(folds):
            fitting, target = train[folds != held], folds == held
            p[target] = softmax(z[train[target]]/temperature(z[fitting], truth[fitting]), axis=1)
        prepared[name] = p
    return prepared


def run_partition(spec, parameters, data, selected):
    provider = lambda name, row: data['logits'][name][selected[row]]
    costs = {name: data['costs'][name][selected] for name in spec['models']}
    return execute(spec, parameters, provider, data['lengths'][selected], data['ids'][selected], costs)


def cross_validate(spec, data, fold_entries, inner):
    n = len(data['truth'])
    action, p, calls, elapsed = np.empty(n, int), np.empty((n,4)), np.empty(n, int), np.empty(n)
    for (train, predict, temps), router_targets in zip(fold_entries, inner):
        params = fit_parameters(spec, data, train, temps, router_targets)
        result = run_partition(spec, params, data, predict)
        action[predict], p[predict], calls[predict], elapsed[predict] = (
            result[k] for k in ('actions','probability','call_count','amortised_seconds'))
    return score_fast(data['truth'], action, p, calls, elapsed)


def single(name, rule='argmax', calibrated=False):
    return dict(family='individual', models=[name], decision=rule, calibrated=calibrated, max_calls=1)


# Development-only search. Pair sweeps and static controls share the same OOF encoder fits.

def candidate_specs(order, initial, fallback):
    for k in range(2, len(order)+1):
        for method in ('vote','uniform','weighted','stack','stack-features'):
            for rule in (('argmax',) if method == 'vote' else ('argmax','risk')):
                yield dict(family='static', models=order[:k], decision=rule,
                           calibrated=method != 'vote', max_calls=k, fusion=method)
        yield dict(family='static', models=order[:k], decision='argmax',
                   calibrated=False, max_calls=k, fusion='uniform')
    for start in initial:
        others = [name for name in fallback if name != start]
        for second in others:
            for name in SIGNALS:
                for fraction in BUDGETS:
                    for gate in ('stream','batch'):
                        yield dict(family='gate', models=[start,second], max_calls=2, base_context='trained',
                                   decision='risk', calibrated=True, signal=name, gate=gate, budget=fraction)
            if start == 'bert/truncated/mean-logits' and second.split('/')[1] != 'truncated':
                for direct in (True, False):
                    yield dict(family='context', models=[start,second], decision='risk', calibrated=True,
                               max_calls=1 if direct else 2, max_reference_tokens=512, direct=direct)
        if others:
            for penalty in (0., 1., 5., 20., 100.):
                yield dict(family='utility', models=[start,*others], decision='risk', calibrated=True,
                           max_calls=2, lambda_cost_per_second=penalty)


def choose(candidates, reference):
    candidates = list(candidates)
    picks = {}
    signs = {'macro-f1': -1, 'qwk': -1, 'nll': 1, 'cost': 1, 'security-rates': 1,
             'ucr-constrained': 1, 'sucr-constrained': 1, 'compute': 1}
    for objective in OBJECTIVES:
        rows, metric = list(candidates), objective
        if objective.endswith('-constrained'):
            metric = objective.split('-')[0]
            rows = [r for r in rows if r['development']['macro-f1'] >= reference['macro-f1']-.005 and
                    r['development']['ocr'] <= reference['ocr']+.01]
        if objective == 'compute':
            metric = 'seconds'
            rows = [r for r in rows if r['development']['macro-f1'] >= reference['macro-f1']-.005 and
                    r['development']['cost'] <= reference['cost']+.135]
        if rows:
            picks[objective] = min(rows, key=lambda row: (signs[objective]*row['development'][metric],
                                                          row['development']['seconds'], row['id']))['id']
        else:
            picks[objective] = None
    return picks


def freeze(path, manifest, plan, output):
    start = monotonic()
    destination = output/'frozen-policies.json'
    identity = {'source': fingerprint(manifest), 'checkpoint_plan': fingerprint(plan),
                'implementation_sha256': file_sha(HERE), 'design_sha256': manifest['partition_source_sha256']}
    if destination.exists():
        if read_json(destination)['identity'] != identity:
            raise ValueError('An incompatible policy freeze is already present')
        print('Existing policy freeze verified.')
        return
    data = read_predictions(path, manifest, plan, 'oof')
    folds = folds_for(data)
    searched = {}

    def add(spec):
        key = fingerprint(spec)
        if key not in searched:
            values = cross_validate(spec, data, folds, inner)
            searched[key] = dict(id=key, policy=spec, development=values)
        return searched[key]

    inner = [None]*len(folds)
    raw = {name: add(single(name)) for name in data['logits']}
    for name in raw:
        add(single(name, 'risk', True))
    ranked = [sorted(raw, key=lambda n: (sign*raw[n]['development'][key], n))[:3]
              for key, sign in (('macro-f1',-1),('cost',1),('seconds',1))]
    history = [name for name in HISTORICAL if name in raw]
    shortlist = list(dict.fromkeys([*history, *ranked[0], *ranked[1], *ranked[2]]))[:FRONTIER_LIMIT]
    initial = list(dict.fromkeys([*ranked[0][:2], *history[1:2]]))
    order = history or sorted(raw, key=lambda n: (-raw[n]['development']['macro-f1'], n))[:5]
    fallback = list(dict.fromkeys([*shortlist, *initial]))
    inner = [inner_calibrations(data, train, fallback) for train, _, _ in folds]
    for spec in candidate_specs(order, initial, fallback):
        add(spec)
    if shortlist != order:
        for spec in candidate_specs(shortlist[:5], [], ()):
            add(spec)
    reference = raw[order[0]]
    selections = choose(searched.values(), reference['development'])
    for family in ('individual','static','gate','context','utility'):
        selections.update({f'{family}/{key}': value for key, value in
                           choose((r for r in searched.values() if r['policy']['family'] == family),
                                  reference['development']).items()})
    selected = {value for value in selections.values() if value is not None}
    controls = {'historical-primary-argmax': reference['id']}
    if len(order) > 1:
        matched_gate = dict(family='gate', models=order[:2], max_calls=2, base_context='trained',
                            decision='risk', calibrated=True, signal='confidence', gate='batch', budget=.3)
        controls['historical-order/2/confidence-batch-30pct'] = add(matched_gate)['id']
    for n in range(2, len(order)+1):
        for variant in ('vote','uniform','weighted','stack','stack-features'):
            for calibrated, rule in ((True,'risk'), (True,'argmax'), (False,'argmax')):
                policy = dict(family='static', models=order[:n], max_calls=n, calibrated=calibrated,
                              decision=rule, fusion=variant)
                key = fingerprint(policy)
                if key in searched:
                    controls[f'historical-order/{n}/{variant}/{rule}/{"cal" if calibrated else "raw"}'] = key
    selected.update(controls.values())
    all_rows = np.arange(len(data['truth']))
    temps = {name: temperature(z, data['truth']) for name, z in data['logits'].items()}
    targets = inner_calibrations(data, all_rows, fallback)
    policies = {}
    for key in sorted(selected):
        searched_policy = searched[key]
        spec = searched_policy['policy']
        components = {
            'm0': spec['models'][0], 'g': spec.get('base_context', spec['models'][0].split('/')[1]),
            's': spec.get('signal', spec['family']), 'r': spec.get('gate', spec['family']),
            'a': spec['models'][1:], 'f': spec.get('fusion', 'uniform of obtained probabilities'),
            'd': spec['decision'], 'max_calls': spec['max_calls'],
        }
        if spec['family'] == 'context':
            components['g'] = 'length chooses the only checkpoint' if spec['direct'] else 'initial truncation then length-gated context'
        policies[key] = {**searched_policy, 'components': components,
                         'parameters': fit_parameters(spec, data, all_rows, temps, targets)}
    receipt = dict(schema_version=1, frozen=True, identity=identity, selector=CALIBRATION,
                   seed=SEED, label_order=list(LABELS), reference_cost=COST.tolist(),
                   history_order=order, shortlist=shortlist, selections=selections, reference_controls=controls,
                   policies=policies, checkpoint_identities=data['checkpoints'], development_documents=len(all_rows),
                   budgets=list(BUDGETS), test_accessed=False, compute_model='measured batch-share seconds for actual calls',
                   constraint_reference={'ocr_additive': .01, 'macro_f1_additive': -.005, 'raw_cost_additive': .135})
    write_json(output/'development-search.json', dict(identity=identity, candidates=list(searched.values())), compact=True)
    write_json(destination, receipt, compact=True)
    print(f'Froze {len(policies)} policies after {len(searched)} complete development comparisons '
          f'({monotonic()-start:.1f} seconds).')


def fit_metrics(data, executed):
    p, actions = executed['probability'], executed['actions']
    truth, initial = data['truth'], executed['initial']
    row = scores(truth, p, decisions=actions)
    metrics = metric_values(row)
    metrics['normalised_cost'] = row['mean_normalized_realized_cost']
    metrics['calls'] = dict(sorted(Counter(executed['call_count'].tolist()).items()))
    metrics['mean_batch_share_seconds'] = float(executed['amortised_seconds'].mean())
    metrics['call_fraction'] = float(np.mean(executed['call_count'] > 1))
    metrics['rescue'] = int(np.sum((initial != truth) & (actions == truth)))
    metrics['harm'] = int(np.sum((initial == truth) & (actions != truth)))
    opportunity = np.where(executed['call_count'] > 1, truth, initial)
    metrics['retrospective_perfect_correction_cost'] = float(COST[truth,opportunity].mean())
    metrics['retrospective_perfect_correction_macro_f1'] = scores(truth, p, decisions=opportunity)['macro']['f1']
    metrics['per_class'] = row['per_class']
    metrics['reliability'] = row['reliability']
    metrics['subgroups'] = {}
    for group, values in (('language', data['language']), ('bert_length', np.where(data['lengths'] > 512, '>512','≤512'))):
        metrics['subgroups'][group] = {}
        for value in np.unique(values):
            take = values == value
            detail = scores(truth[take], p[take], decisions=actions[take])
            metrics['subgroups'][group][str(value)] = {'documents': int(take.sum()), 'macro_f1': detail['macro']['f1'],
                                                      'ucr': detail['ucr'], 'sucr': detail['sucr'],
                                                      'raw_cost': detail['mean_realized_cost']}
    metrics['sensitivity'] = []
    dist = RANK[:, None]-RANK[None,:]
    for power in (1, 2):
        for multiplier in (1,2,3,5,10):
            matrix = np.abs(dist)**power*np.where(dist > 0, multiplier, 1)
            alternate = decision(p, 'risk', matrix)
            metrics['sensitivity'].append(dict(power=power, multiplier=multiplier,
                frozen_action_cost=float(matrix[truth,actions].mean()),
                min_risk_cost=float(matrix[truth,alternate].mean()), min_risk_sucr=float(np.mean(truth-alternate >= 2))))
    rate_cost = 2*(dist >= 1) + 3*(dist >= 2) + (dist <= -1)
    rate_action = decision(p, 'risk', rate_cost)
    metrics['weighted_security_rates'] = {
        'weights': [2,3,1], 'frozen_action_cost': float(rate_cost[truth, actions].mean()),
        'min_risk_cost': float(rate_cost[truth, rate_action].mean()),
    }
    return metrics


def paired_uncertainty(truth, groups, reference, choices):
    families, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(families), np.full(len(families), 1/len(families)), size=5000).astype(float)
    swaps = rng.integers(2, size=weights.shape, dtype=np.int8).astype(float)
    names = ('macro_f1','qwk','raw_cost','sucr')
    tolerances = (.005,.01,.135,.005)

    def counts(pred):
        return np.bincount(16*inverse+4*truth+pred, minlength=16*len(families)).reshape(len(families),16)

    def compute(conf):
        conf = conf.reshape(-1,4,4)
        counts = conf.sum((1,2))
        d = RANK[:,None]-RANK[None,:]
        f1 = (2*np.diagonal(conf,axis1=1,axis2=2)/np.maximum(conf.sum(1)+conf.sum(2),1)).mean(axis=1)
        mse = (conf*d**2).sum((1,2))
        expected = (conf.sum(2)[:,:,None]*conf.sum(1)[:,None,:]*d**2).sum((1,2))/counts
        qwk = 1 - np.divide(mse, expected, out=np.full_like(expected,np.nan), where=expected > 0)
        return np.stack((f1,qwk,(conf*COST).sum((1,2))/counts,(conf*(d>=2)).sum((1,2))/counts),axis=1)
    reference_counts = counts(reference)
    reference_point = reference_counts.sum(0)
    base = compute(weights @ reference_counts)
    point = compute(reference_point)[0]
    intervals = {}
    for key, action in choices.items():
        after = counts(action)
        after_point = after.sum(0)
        effect = compute(after_point)[0] - point
        delta = compute(weights @ after)-base
        moved = swaps @ (after-reference_counts)
        null = np.abs(compute(after_point-moved)-compute(reference_point+moved))
        intervals[key] = {}
        for i, metric in enumerate(names):
            low, high = np.nanpercentile(delta[:,i],[2.5,97.5]).tolist()
            threshold = tolerances[i]
            defined = np.isfinite(null[:,i])
            p = (1+np.sum((null[:,i] >= abs(effect[i])-1e-14) & defined))/(1+defined.sum())
            intervals[key][metric] = dict(effect=float(effect[i]), ci95=[low,high], p_raw=float(p),
                                          within_practical_band=bool(low >= -threshold and high <= threshold))
    for family in (('macro_f1','raw_cost'),('qwk','sucr')):
        rows = sorted((v[metric] for v in intervals.values() for metric in family), key=lambda r:r['p_raw'])
        monotone = 0.
        for i, row in enumerate(rows):
            monotone = max(monotone,min(1.,row['p_raw']*(len(rows)-i)))
            row['p_holm'] = monotone
    return intervals


def evaluate(path, manifest, plan, output):
    frozen_path = output/'frozen-policies.json'
    if not frozen_path.is_file():
        raise ValueError('Held-out access requires a current, complete policy freeze')
    frozen = read_json(frozen_path)
    if (not frozen.get('frozen') or frozen.get('test_accessed')
            or frozen['identity'] != {'source': fingerprint(manifest), 'checkpoint_plan': fingerprint(plan),
                                     'implementation_sha256': file_sha(HERE),
                                     'design_sha256': manifest['partition_source_sha256']}):
        raise ValueError('Held-out access requires a current, complete policy freeze')
    freeze_sha = file_sha(frozen_path)
    summary_path = output/'results-summary.json'
    if summary_path.is_file():
        existing = read_json(summary_path)
        if (existing['policy_freeze_sha256'] != freeze_sha
                or any(file_sha(output/name) != checksum for name,checksum in existing['traces'].items())):
            raise ValueError('Stored evaluation does not match the frozen policy or route traces')
        print('Existing frozen policy evaluation verified.')
        return
    report = {}
    trace_digests = {}
    for role in (('assessment',) if manifest['fixture'] else ('assessment','test-transfer')):
        data = read_predictions(path, manifest, plan, role)
        results, actions, traces = {}, {}, {}
        used = np.arange(len(data['truth']))
        for key, row in frozen['policies'].items():
            executed = run_partition(row['policy'], row['parameters'], data, used)
            results[key] = fit_metrics(data, executed)
            actions[key] = executed['actions']
            traces[key] = {name: data['ids'][mask].tolist() for name, mask in executed['calls'].items()}
        reference = frozen['reference_controls']['historical-primary-argmax']
        hindsight = {}
        for objective, metric, sign in (('macro-f1','macro_f1',-1),('qwk','qwk',-1),
                                        ('cost','mean_realized_cost',1),('nll','nll',1)):
            chosen = frozen['selections'][objective]
            observed = results[chosen][metric]
            best = min(sign*r[metric] for r in results.values())
            hindsight[objective] = dict(frozen=observed, best_among_frozen_descriptive=best*sign,
                                        regret=max(0., sign*observed-best))
        report[role] = dict(documents=len(used), families=len(np.unique(data['groups'])),
                            policy_metrics=results, checkpoints=data['checkpoints'],
                            descriptive_selection_regret=hindsight,
                            conditional_family_intervals=paired_uncertainty(data['truth'],data['groups'],actions[reference],actions))
        write_json(output/f'{role}-routes.json', traces, compact=True)
        trace_digests[f'{role}-routes.json'] = file_sha(output/f'{role}-routes.json')
    write_json(summary_path, dict(policy_freeze_sha256=freeze_sha, results=report, traces=trace_digests,
               uncertainty='Descriptive 95% paired family bootstrap, conditional on the fixed fits. '
                           'Two-sided whole-family swaps require exchangeability. Holm adjustment is applied '
                           'within each held-out role jointly across F1/cost and separately across QWK/SUCR.'), compact=True)
    print('Wrote frozen held-out policy evaluation and local per-call traces.')


# Timed execution on actual selected checkpoints; deployment with precomputed segmentation.

def benchmark(path, manifest, output, device):
    import torch

    frozen_path = output/'frozen-policies.json'
    frozen = read_json(frozen_path)
    if not frozen.get('frozen') or frozen['identity']['source'] != fingerprint(manifest):
        raise ValueError('Timing requires the exact frozen policy and encoder catalogue')
    stage = encoder_stage()
    gpu = stage.allocated_gpus((device,), allow_busy=False)[device]
    target = output/'benchmark.json'
    if target.is_file():
        existing = read_json(target)
        if existing['policy_freeze_sha256'] != file_sha(frozen_path):
            raise ValueError('Saved benchmark does not match the frozen policy')
        if existing['hardware'] == gpu['gpu']:
            print(f'Existing {gpu["gpu"]} policy benchmark verified.')
            return
        target = output/f'benchmark-{gpu["gpu"].replace(" ", "-")}.json'
    locks = ROOT/'outputs/.encoder-gpu-locks'
    locks.mkdir(exist_ok=True)
    with (locks/f'{gpu["gpu_uuid"]}.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.cuda.device(device):
            report = time_policies(stage, path, manifest, frozen, device)
    write_json(target, dict(hardware=gpu['gpu'], policy_freeze_sha256=file_sha(frozen_path), **report), compact=True)
    print(f'Measured {len(report["scenarios"])} actual policy scenarios on {gpu["gpu"]}.')


def time_policies(stage, path, manifest, frozen, device):
    import torch

    stage.load_training_dependencies()
    jobs = {configuration(j): j for j in manifest['jobs'] if j['config']['partition'] == 'refit'}
    anchor = jobs[frozen['history_order'][0]]
    _, source = stage.source_partition(anchor['config'], anchor['identity'], 'train')
    subset = [source[i] for i in manifest['partition_design']['refit']['fit']]
    chosen = stage.sample(subset, 12 if manifest['fixture'] else 32, SEED)
    identifiers = np.asarray([row['doc_id'] for row in chosen])
    ref = stage.load_tokenizer('bert')
    start = perf_counter()
    lengths = np.asarray([len(ids) for ids in ref([r['text'] for r in chosen], verbose=False).input_ids])
    shared = perf_counter()-start
    states = {}
    lookups = [frozen['reference_controls']['historical-primary-argmax']]
    for label in ('static/macro-f1','gate/cost','context/cost','utility/cost'):
        selected = frozen['selections'].get(label)
        if selected and selected not in lookups:
            lookups.append(selected)
    control = frozen['reference_controls'].get('historical-order/2/confidence-batch-30pct')
    if control and control not in lookups:
        lookups.append(control)

    cases = []
    for key in lookups:
        policy = frozen['policies'][key]
        spec = policy['policy']
        models = {}
        profile = {'load_seconds': 0., 'data_read_seconds': 0., 'tokenisation_and_collation_seconds': 0.,
                   'forward_and_copy_seconds': 0.}

        def obtain(name, row):
            cfg = jobs[name]['config']
            if name not in states:
                start_read = perf_counter()
                _, records = stage.source_partition(cfg, jobs[name]['identity'], 'train')
                states[name] = {i: records[i] for i in identifiers}
                profile['data_read_seconds'] += perf_counter()-start_read
            if name not in models:
                start_load = perf_counter()
                tokenizer = ref if cfg['model'] == 'bert' else stage.load_tokenizer(cfg['model'])
                model = stage.configure_head(stage.load_model(cfg['model']), cfg).cuda().eval()
                window = max(model.config.attention_window) if cfg['model'] == 'longformer' else None
                directory = path/jobs[name]['relative_path']
                item = read_json(directory/'checkpoint-index.json')['criteria'][CALIBRATION]
                weight = directory/item['snapshot']
                if file_sha(weight) != item['weights_sha256']:
                    raise ValueError('Timing checkpoint differs from the frozen selection')
                stage.verify_checkpoint(model, weight, jobs[name])
                models[name] = model, tokenizer, stage.Collator(tokenizer, window)
                profile['load_seconds'] += perf_counter()-start_load
            model, tokenizer, collate = models[name]
            out = []
            for idx in row:
                start_token = perf_counter()
                data = stage.EncodedDataset([states[name][identifiers[idx]]], tokenizer, ref, cfg)
                batch = collate([data[0]])
                profile['tokenisation_and_collation_seconds'] += perf_counter()-start_token
                start_gpu = perf_counter()
                out.append(stage.forward(model, batch, torch.bfloat16)[0].cpu().numpy()[0])
                profile['forward_and_copy_seconds'] += perf_counter()-start_gpu
            return np.asarray(out)

        def call(size):
            ids = np.asarray(size)
            provider = lambda name, row: obtain(name, ids[row])
            costs = {name: np.zeros(len(ids)) for name in spec['models']}
            return execute(spec, policy['parameters'], provider, lengths[ids], identifiers[ids], costs)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = perf_counter()
        with torch.inference_mode():
            cold = call(np.arange(len(identifiers)))
            cold_elapsed = perf_counter()-t0
            cold_profile = profile.copy()
            for _ in range(2):
                call(np.arange(len(identifiers)))
            profile = {field: 0. for field in profile}
            warm_start = perf_counter()
            elapsed = []
            for _ in range(3):
                partitions = ([np.arange(len(identifiers))] if spec.get('gate') == 'batch'
                              else [np.asarray([i]) for i in range(len(identifiers))])
                for rows in partitions:
                    call_start = perf_counter()
                    call(rows)
                    elapsed.append(perf_counter()-call_start)
            amortised = (perf_counter()-warm_start)/(3*len(identifiers))
        cases.append(dict(policy=key, family=spec['family'], cold_elapsed_seconds=cold_elapsed,
                          cold_profile=cold_profile, warm_profile=profile,
                          warm_elapsed_ms_per_document=amortised*1000,
                          timing_unit='cohort' if spec.get('gate') == 'batch' else 'document',
                          warm_p50_seconds=float(np.percentile(elapsed, 50)), warm_p95_seconds=float(np.percentile(elapsed, 95)),
                          actual_calls={name: int(mask.sum()) for name, mask in cold['calls'].items()},
                          peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved(device)/2**30))
        models.clear()
        gc.collect()
    return dict(documents=len(identifiers), batch_documents=1, warmup_cohorts=2, repeats=3,
                reference_tokenisation_seconds=shared, scenarios=cases,
                segmentation='precomputed; on-the-fly segmentation excluded', precision='BF16 autocast')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify-fixed','verify-cohort','fit','evaluate','benchmark'))
    parser.add_argument('--root', type=Path, default=OOF)
    parser.add_argument('--suite', choices=('baseline','semantic','core','full'), default='core')
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if args.action == 'verify-fixed':
        verify_fixed(args.suite)
        return
    path, manifest, plan = source_manifest(args.root, args.suite, args.manifest, fixture=args.fixture)
    if args.action == 'verify-cohort':
        print(f'{len(manifest["jobs"])} complete OOF/refit entries; evaluation freeze matches.')
        return
    version = fingerprint([fingerprint(manifest), file_sha(HERE)])
    output = path/'policies'/version
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'fit':
            freeze(path, manifest, plan, output)
        elif args.action == 'evaluate':
            evaluate(path, manifest, plan, output)
        else:
            benchmark(path, manifest, output, args.device)


if __name__ == '__main__':
    main()
