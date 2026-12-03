#!/usr/bin/env python
"""Freeze clean validation policies, then evaluate them on saved test predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib.util
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from sensdoc.data import BASELINE, DATA, LABELS, ROOT, SEEDS, file_sha, fingerprint, read_json, write_json
from sensdoc.scoring import (COST, PRIMARY_TRACK, configuration_key, metric_values, scores,
                             validate_manifest, verified_prediction, verify_frozen_selection)


OUTPUT = ROOT/'outputs/decision-analysis'
SEED = 2303
POOL_SIZE = 4
F1_SLACK = .03
WEIGHT_PENALTY = .02
STACK_C = .25
MULTIPLIERS = (1, 2, 3, 5, 10)
RANK = np.arange(len(LABELS))
COST_MATRIX = np.asarray(COST)


# Source predictions and development-only model ordering

def experiment(root):
    manifest = read_json(root/'experiment-manifest.json')
    validate_manifest(manifest)
    plan = read_json(root/'evaluation-plan.json')
    frozen = plan['validation_selections']['clean']
    selection_path = root/frozen['file']
    if file_sha(selection_path) != frozen['sha256']:
        raise ValueError('Frozen clean validation selection checksum differs')
    selection = read_json(selection_path)
    split_path = DATA/'clean/split-manifest.json'
    if file_sha(split_path) != selection['split_sha256']:
        raise ValueError('Frozen clean split and validation selection disagree')
    jobs = {(configuration_key(c['model'], c['context']), c['seed']): job
            for job in manifest['jobs'] if (c := job['config'])['dataset_protocol'] == 'clean'}
    return manifest, plan, selection, read_json(split_path), jobs


def aligned(rows, split, role):
    ids = sorted(split['partition_ids'][role])
    by_id = {row['doc_id']: row for row in rows}
    if set(by_id) != set(ids) or len(by_id) != len(rows):
        raise ValueError(f'Prediction membership differs from frozen {role} cohort')
    ordered = [by_id[doc_id] for doc_id in ids]
    for row in ordered:
        source = split['documents'][row['doc_id']]
        if any(row[key] != source[key] for key in ('label', 'language', 'group_id', 'text_sha256')):
            raise ValueError(f'Prediction identity differs from frozen {role} cohort')
    return ordered


def collect_predictions(root, plan, split, jobs, configs, role):
    data, descriptors, benchmark, fanout = {}, None, {}, {}
    for config in configs:
        data[config], benchmark[config], fanout[config] = [], [], []
        for seed in SEEDS:
            job = jobs[config, seed]
            out = root/job['relative_path']
            verify_frozen_selection(root, plan, job)
            if role == 'validation':
                index = read_json(out/'checkpoint-index.json')
                item = index['criteria'][PRIMARY_TRACK]
                path = item['predictions']
                expected = {'file': path, 'sha256': item['predictions_sha256']}
                epoch, weights = item['epoch'], item['weights_sha256']
            else:
                report = read_json(out/'test-report.json')
                item = report['results'][PRIMARY_TRACK]
                path = item['predictions']
                expected = {'file': path, 'sha256': item['predictions_sha256']}
                epoch, weights = item['epoch'], item['checkpoint_sha256']
                payload = read_json(out/path)
                support = len(payload['predictions'])
                benchmark[config].append({
                    'a40_batch_forward_ms_per_doc': 1000*sum(b['seconds'] for b in payload['batches'])/support,
                    'a40_test_pipeline_ms_per_doc': 1000*item['metrics']['seconds']/support,
                    'a40_individual_peak_gib': report['peak_gpu_allocated_bytes']/2**30,
                    'model_parameters': read_json(out/'evaluate-environment.json')['params'],
                })
            saved = verified_prediction(out/path, expected, key=job['key'], role=role, epoch=epoch, weights=weights)
            rows = aligned(saved, split, role)
            current = ([row['true_label_id'] for row in rows], [row['group_id'] for row in rows],
                       [row['reference_bert_tokens'] for row in rows])
            if descriptors is not None and current != descriptors:
                raise ValueError(f'Models disagree on the aligned {role} labels or features')
            descriptors = current
            data[config].append(np.asarray([row['logits'] for row in rows]))
            fanout[config].append(np.asarray([row['chunk_count'] for row in rows]))
    truth, groups, lengths = map(np.asarray, descriptors)
    return data, truth, groups, lengths, benchmark, fanout


def developmental_order(selection, predictions, truth):
    metrics = {name: {metric: values['mean'] for metric, values in entry.items()}
               for name, entry in selection['aggregate'][PRIMARY_TRACK].items()}
    top = min(metrics, key=lambda name: (-metrics[name]['macro_f1'], name))
    # Freeze alternatives relative to the conventional validation leader.
    # Require at least one cost-oriented candidate and measure complementarity here only.
    eligible = {name for name in metrics if metrics[name]['macro_f1'] >= metrics[top]['macro_f1']-F1_SLACK}
    if len(eligible) < POOL_SIZE:
        eligible.update(sorted(metrics, key=lambda name: (-metrics[name]['macro_f1'], name))[:POOL_SIZE])
    cost = min(eligible, key=lambda name: (metrics[name]['mean_realized_cost'], name))
    order = list(dict.fromkeys((top, cost)))
    actions = {name: np.argmax(logits, axis=-1) for name, logits in predictions.items()}
    y = truth[None, :]
    fastest = min(eligible, key=lambda name: (metrics[name]['seconds_per_document'], name))
    if fastest not in order:
        order.append(fastest)
    while len(order) < POOL_SIZE:
        old = np.min([COST_MATRIX[y, actions[name]] for name in order], axis=0)
        name = min(eligible-set(order), key=lambda candidate: (
            np.minimum(old, COST_MATRIX[y, actions[candidate]]).mean(),
            metrics[candidate]['seconds_per_document'], candidate))
        order.append(name)
    return order, {name: metrics[name] for name in order}


# Development fitting. Temperature and weights remain valid probability maps.

def temperature(logits, y):
    truth = np.arange(len(y)), y

    def nll(log_t):
        prob = softmax(logits/np.exp(log_t), axis=-1)
        return -np.log(prob[truth].clip(1e-15)).mean()

    estimate = minimize_scalar(nll, bounds=(-2.3, 2.3), method='bounded')
    if not estimate.success:
        raise ValueError('Temperature fitting failed')
    return float(np.exp(estimate.x))


def weight_fit(probability, y):
    size = len(probability)
    prior = np.full(size, 1/size)
    observed = probability[:, np.arange(len(y)), y]

    def objective(weights):
        return -np.log((weights@observed).clip(1e-15)).mean() + WEIGHT_PENALTY*np.sum((weights-prior)**2)

    result = minimize(objective, prior, bounds=[(0, 1)]*size, method='SLSQP',
                      constraints={'type': 'eq', 'fun': lambda w: w.sum()-1},
                      options={'ftol': 1e-10, 'maxiter': 300})
    if not result.success or not np.isclose(result.x.sum(), 1):
        raise ValueError('Probability weight fitting failed')
    weights = result.x.clip(0, 1)
    return weights/weights.sum()


def features(p, lengths, enriched):
    raw = p.transpose(1, 0, 2).reshape(len(lengths), -1)
    if not enriched:
        return raw
    entropy = -(p*np.log(p.clip(1e-15))).sum(axis=-1).T
    actions = p.argmax(axis=-1)
    agreement = (actions == actions[:1]).mean(axis=0)
    return np.column_stack((raw, np.log1p(lengths), entropy, agreement, p.std(axis=0)))


def fit_stacker(x, y):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=STACK_C, max_iter=500).fit(scaler.transform(x), y)
    if list(model.classes_) != list(RANK):
        raise ValueError('Development fold lacks a sensitivity class')
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist())


def stack_predict(weights, x):
    return softmax(((x-weights['mean'])/weights['scale'])@np.asarray(weights['coefficients']).T
                   + weights['intercept'], axis=-1)


def calibrated(z, temps):
    return softmax(z/np.asarray(temps)[:, None, None], axis=-1)


def development_cv(z, y, groups, lengths):
    diagnostic = {name: np.zeros((len(y), len(LABELS))) for name in ('probability', 'features')}
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for fit, hold in folds.split(lengths, y, groups):
        if set(groups[fit]) & set(groups[hold]):
            raise ValueError('Group leakage in development diagnostics')
        temps = [temperature(item[fit], y[fit]) for item in z]
        p_fit, p_hold = calibrated(z[:, fit], temps), calibrated(z[:, hold], temps)
        for name in diagnostic:
            weights = fit_stacker(features(p_fit, lengths[fit], name == 'features'), y[fit])
            diagnostic[name][hold] = stack_predict(weights, features(p_hold, lengths[hold], name == 'features'))
    return {name: metric_values(scores(y, p)) for name, p in diagnostic.items()}


def fit(root, output):
    manifest, plan, selection, split, jobs = experiment(root)
    configs = selection['allowed_configurations']
    data, truth, groups, lengths, _, _ = collect_predictions(root, plan, split, jobs, configs, 'validation')
    order, selected = developmental_order(selection, data, truth)
    fold_reports, fits = {}, {}
    for i, seed in enumerate(SEEDS):
        z = np.stack([data[name][i] for name in order])
        temps = [temperature(logits, truth) for logits in z]
        probability = calibrated(z, temps)
        weights = [weight_fit(probability[:k], truth).tolist() for k in range(1, len(order)+1)]
        fits[str(seed)] = dict(temperatures=temps, weights=weights,
                               stackers={name: fit_stacker(features(probability, lengths, name == 'features'), truth)
                                         for name in ('probability', 'features')})
        fold_reports[str(seed)] = development_cv(z, truth, groups, lengths)
    policy = dict(schema_version=1, experiment_sha=fingerprint(manifest), evaluation_plan_sha=fingerprint(plan),
                  checkpoint_selection=PRIMARY_TRACK, pool=order, validation_metrics=selected, seeds=fits,
                  development_group_cv=fold_reports, development_documents=len(truth),
                  development_families=len(np.unique(groups)), feature_definitions=['log1p BERT reference length',
                  'per-model entropy', 'argmax agreement with the primary', 'per-class probability SD'],
                  source='checkpoint-selection validation; exploratory; no base-model cross-fitting')
    path = output/'frozen-policies.json'
    if path.exists():
        if read_json(path) != policy:
            raise ValueError('A different policy freeze occupies this output directory')
    else:
        write_json(path, policy, compact=True)
    print(f'Frozen development-only pool: {", ".join(order)}', flush=True)


# Frozen test transfer and retrospective diagnostics

def risk(probability, matrix=COST_MATRIX):
    return np.argmin(probability @ matrix, axis=-1)


def metrics(y, probability, decision):
    result = scores(y, probability, decisions=decision)
    return dict(metrics=metric_values(result),
                confusion_matrix=result['confusion_matrix'], reliability=result['reliability'],
                restricted_to_public=result['restricted_to_public'],
                confidential_to_public=result['confidential_to_public'])


def paired_rescue(truth, primary, other):
    primary_wrong, other_wrong = primary != truth, other != truth
    primary_cost, other_cost = COST_MATRIX[truth, primary], COST_MATRIX[truth, other]
    return dict(disagreement=float(np.mean(primary != other)),
                double_fault=float(np.mean(primary_wrong & other_wrong)),
                correct_rescues=int(np.sum(primary_wrong & ~other_wrong)),
                harmful_substitutions=int(np.sum(~primary_wrong & other_wrong)),
                cost_reductions=int(np.sum(other_cost < primary_cost)), cost_increases=int(np.sum(other_cost > primary_cost)),
                severe_rescues=int(np.sum((truth-primary >= 2) & (truth-other < 2))),
                severe_harm=int(np.sum((truth-primary < 2) & (truth-other >= 2))))


def stratified_rescue(truth, primary, other, language, lengths, fanout):
    strata = {'Language': language,
              'BERT reference length': np.where(lengths > 512, '>512', '≤512'),
              'Primary Gemma chunks': np.select([fanout <= 2, fanout <= 4], ['1–2', '3–4'], default='5+')}
    rows = []
    for dimension, labels in strata.items():
        for label in np.unique(labels):
            mask = labels == label
            rows.append(dict(dimension=dimension, group=label, documents=int(mask.sum()),
                             **paired_rescue(truth[mask], primary[mask], other[mask])))
    return rows


def inference_scenarios(benchmark, order):
    """Cost scenarios from separate production A40 trials, with explicit boundaries."""
    means = {name: {metric: float(np.mean([row[metric] for row in benchmark[name]]))
                    for metric in benchmark[name][0]} for name in order}
    series = []
    for k in range(1, len(order)+1):
        chosen = [means[name] for name in order[:k]]
        forward = sum(row['a40_batch_forward_ms_per_doc'] for row in chosen)
        series.append(dict(
            models=k, estimated_serial_batch_forward_ms_per_doc=forward,
            estimated_serial_test_pipeline_ms_per_doc=sum(row['a40_test_pipeline_ms_per_doc'] for row in chosen),
            estimated_additive_batch_forward_gpu_hours_per_million_docs=forward/3.6,
            largest_individual_peak_gib=max(row['a40_individual_peak_gib'] for row in chosen),
            fp32_resident_parameter_gib_assumption=sum(row['model_parameters']*4/2**30 for row in chosen)))
    return dict(individual=means, nested=series,
                interpretation='Indicative sums of independent A40 batch-throughput timings. Actual concurrent wall time and combined peak are unmeasured.')


def transfer(root, output):
    policy = read_json(output/'frozen-policies.json')
    manifest, plan, _, split, jobs = experiment(root)
    if (fingerprint(manifest) != policy['experiment_sha'] or fingerprint(plan) != policy['evaluation_plan_sha']
            or policy['checkpoint_selection'] != PRIMARY_TRACK):
        raise ValueError('Frozen decision policies and baseline lineage disagree')
    order = policy['pool']
    data, truth, groups, lengths, benchmark, fanout = collect_predictions(root, plan, split, jobs, order, 'test')
    languages = np.array([split['documents'][doc_id]['language'] for doc_id in sorted(split['partition_ids']['test'])])
    results = {}
    contrast_actions = {}
    for i, seed in enumerate(SEEDS):
        fitting = policy['seeds'][str(seed)]
        z = np.stack([data[name][i] for name in order])
        uncal = softmax(z, axis=-1)
        p = calibrated(z, fitting['temperatures'])
        observed = z.argmax(axis=-1)
        raw_primary = observed[0]
        individual, nested, stacking = {}, [], {}
        for j, config in enumerate(order):
            individual[config] = {
                'raw_argmax': metrics(truth, uncal[j], observed[j]),
                'calibrated_argmax': metrics(truth, p[j], observed[j]),
                'raw_risk': metrics(truth, uncal[j], risk(uncal[j])),
                'calibrated_risk': metrics(truth, p[j], risk(p[j])),
            }
        diagnostic = {'single_argmax': raw_primary, 'single_calibrated_risk': risk(p[0])}
        for k in range(1, len(order)+1):
            mean_raw = uncal[:k].mean(axis=0)
            mean_cal = p[:k].mean(axis=0)
            weighted = np.einsum('m,mnc->nc', fitting['weights'][k-1], p[:k])
            vote = np.eye(len(LABELS))[observed[:k]].sum(axis=0)
            # Among tied vote counts, prefer the tied class with highest uniform raw probability.
            vote_class = np.argmax(np.where(vote == vote.max(axis=1, keepdims=True), mean_raw, -1), axis=-1)
            oracle_index = np.argmin(COST_MATRIX[truth[None, :], observed[:k]], axis=0)
            oracle = observed[oracle_index, np.arange(len(truth))]
            simple = {
                'uniform_raw_argmax': (mean_raw, mean_raw.argmax(axis=1)),
                'uniform_raw_risk': (mean_raw, risk(mean_raw)),
                'uniform_calibrated_argmax': (mean_cal, mean_cal.argmax(axis=1)),
                'uniform_calibrated_risk': (mean_cal, risk(mean_cal)),
                'weighted_calibrated_argmax': (weighted, weighted.argmax(axis=1)),
                'weighted_calibrated_risk': (weighted, risk(weighted)),
                'majority_vote': (mean_raw, vote_class),
                'retrospective_oracle': (mean_raw, oracle),
            }
            if k > 1:
                diagnostic[f'{k}_model_argmax'] = simple['uniform_raw_argmax'][1]
                diagnostic[f'{k}_model_calibrated_risk'] = simple['uniform_calibrated_risk'][1]
            row = dict(models=k, comparisons={name: metrics(truth, q, action) for name, (q, action) in simple.items()},
                       uniform_risk_vs_reference=paired_rescue(truth, raw_primary, risk(mean_cal)),
                       oracle_rescue=paired_rescue(truth, raw_primary, oracle))
            # The oracle and vote use labels/actions from a different decision map. Keep probability
            # metrics for actual probability models and suppress them for these action-only baselines.
            for name in ('majority_vote', 'retrospective_oracle'):
                action_only = row['comparisons'][name]
                action_only.pop('reliability')
                for metric in ('nll', 'ece', 'brier'):
                    action_only['metrics'].pop(metric)
            nested.append(row)
        for name, weights in fitting['stackers'].items():
            posterior = stack_predict(weights, features(p, lengths, name == 'features'))
            stacking[name] = dict(argmax=metrics(truth, posterior, posterior.argmax(axis=1)),
                                  risk=metrics(truth, posterior, risk(posterior)))
            diagnostic[f'{name}_stacker_risk'] = risk(posterior)

        scenarios = []
        distance = RANK[:, None] - RANK[None, :]
        for power in (1, 2):
            for multiplier in MULTIPLIERS:
                matrix = np.abs(distance)**power * np.where(distance > 0, multiplier, 1)
                action = risk(p[0], matrix)
                scenarios.append(dict(power=power, multiplier=multiplier,
                                      realised_scenario_cost=float(matrix[truth, action].mean()),
                                      realised_argmax_scenario_cost=float(matrix[truth, raw_primary].mean()),
                                      **metric_values(scores(truth, p[0], decisions=action))))
        flip = raw_primary != risk(p[0])
        public_to_confidential = (raw_primary == 0) & (risk(p[0]) == 2)
        aggregate_case = dict(documents=int(public_to_confidential.sum()))
        if public_to_confidential.any():
            aggregate_case['mean_probabilities'] = p[0, public_to_confidential].mean(axis=0).tolist()
            aggregate_case['mean_expected_cost'] = (p[0, public_to_confidential] @ COST_MATRIX).mean(axis=0).tolist()
        pairs = [{'models': [order[a], order[b]], **paired_rescue(truth, observed[a], observed[b])}
                 for a, b in combinations(range(len(order)), 2)]
        results[str(seed)] = dict(individual=individual, nested=nested, stacking=stacking, scenarios=scenarios,
                                  risk_flips=int(flip.sum()), public_to_confidential_aggregate=aggregate_case,
                                  complementarity=pairs,
                                  first_pair_strata=stratified_rescue(truth, observed[0], observed[1], languages,
                                                                    lengths, fanout[order[0]][i]))
        contrast_actions[seed] = diagnostic
    payload = dict(schema_version=1, policy_sha=fingerprint(policy), pool=order, documents=len(truth),
                   families=len(np.unique(groups)), results=results, inference=inference_scenarios(benchmark, order),
                   paired_descriptive=policy_contrasts(truth, groups, contrast_actions),
                   status='exploratory transfer to previously inspected test; all choices frozen on checkpoint-selection validation')
    write_json(output/'decision-results.json', payload, compact=True)


def policy_contrasts(truth, groups, actions):
    """Re-use stage 2.2's family resampling on descriptive policy contrasts."""
    spec = importlib.util.spec_from_file_location('paired_comparison', ROOT/'scripts/2.2-model-comparison.py')
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    families, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(families), np.full(len(families), 1 / len(families)), size=5000)
    counts = {name: comparison.grouped_counts(truth, inverse, len(families),
                                              [actions[seed][name] for seed in SEEDS])
              for name in actions[SEEDS[0]]}
    pairs = [('single_calibrated_risk', 'single_argmax')]
    for ending in ('argmax', 'calibrated_risk'):
        seq = [f'single_{ending}', *(f'{k}_model_{ending}' for k in (2, 3, 4))]
        pairs.extend(zip(seq[1:], seq))
    pairs.extend((f'{name}_stacker_risk', '4_model_calibrated_risk') for name in ('probability', 'features'))
    return [dict(after=after, before=before,
                 metrics=comparison.compare_counts(counts[after], counts[before], weights))
            for after, before in pairs]


# Training-derived timing fixture, wholly separate from production measurement

def benchmark(root, output, devices):
    import torch

    spec = importlib.util.spec_from_file_location('encoder_training', ROOT/'scripts/2.1-training-encoders.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    stage.allocated_gpus(list(range(devices)), allow_busy=False)
    stage.load_training_dependencies()
    policy = read_json(output/'frozen-policies.json')
    manifest, plan, _, _, jobs = experiment(root)
    if fingerprint(manifest) != policy['experiment_sha'] or fingerprint(plan) != policy['evaluation_plan_sha']:
        raise ValueError('Benchmark and frozen policies refer to different experiments')
    chosen = [jobs[name, SEEDS[0]] for name in policy['pool']]
    first = chosen[0]
    _, validation = stage.training_partitions(first['config'], first['identity'])
    ids = [row['doc_id'] for row in stage.sample(validation, 32, SEED)]
    batches, snapshots, encoding = [], [], []
    ref = stage.load_tokenizer('bert')
    for job in chosen:
        cfg = job['config']
        verify_frozen_selection(root, plan, job)
        path = root/job['relative_path']
        snapshot = read_json(path/'checkpoint-index.json')['criteria'][PRIMARY_TRACK]
        weight_file = path/snapshot['snapshot']
        if file_sha(weight_file) != snapshot['weights_sha256']:
            raise ValueError('Benchmark checkpoint hash differs')
        snapshots.append(weight_file)
        start = perf_counter()
        _, val = stage.training_partitions(cfg, job['identity'])
        by_id = {row['doc_id']: row for row in val}
        tokenizer = ref if cfg['model'] == 'bert' else stage.load_tokenizer(cfg['model'])
        dataset = stage.EncodedDataset([by_id[i] for i in ids], tokenizer, ref, cfg)
        collate = stage.Collator(tokenizer, None)
        batches.append([collate([dataset[i]]) for i in range(len(dataset))])
        encoding.append(perf_counter()-start)

    def load(index, device):
        start = perf_counter()
        with torch.cuda.device(device):
            job = chosen[index]
            model = stage.load_model(job['config']['model']).cuda().eval()
            stage.verify_checkpoint(model, snapshots[index], job)
        return model, perf_counter()-start

    def forward(index, model, batch):
        return stage.forward(model, batches[index][batch], torch.bfloat16)[0].cpu().numpy()[0]

    def memory(device):
        return dict(allocated_gib=torch.cuda.max_memory_allocated(device)/2**30,
                    reserved_gib=torch.cuda.max_memory_reserved(device)/2**30)

    def distribution(samples):
        return dict(p50_ms=float(np.percentile(samples, 50)*1000), p95_ms=float(np.percentile(samples, 95)*1000),
                    mean_ms=float(np.mean(samples)*1000), docs_per_second=float(1/np.mean(samples)))

    def release():
        gc.collect()
        for device in range(devices):
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    single = []
    with torch.inference_mode():
        for index in range(len(chosen)):
            torch.cuda.reset_peak_memory_stats(0)
            model, loading = load(index, 0)
            for batch in range(4):
                forward(index, model, batch)
            elapsed = []
            for _ in range(3):
                for batch in range(len(ids)):
                    start = perf_counter()
                    forward(index, model, batch)
                    elapsed.append(perf_counter()-start)
            single.append(dict(model=policy['pool'][index], load_seconds=loading, **memory(0),
                               **distribution(elapsed)))
            del model
            release()

    def sequential_loading(k):
        torch.cuda.reset_peak_memory_stats(0)
        start = perf_counter()
        logits, loads = [], []
        with torch.inference_mode():
            for index in range(k):
                model, loading = load(index, 0)
                loads.append(loading)
                for batch in range(4):
                    forward(index, model, batch)
                logits.append([forward(index, model, batch) for batch in range(len(ids))])
                del model
                release()
        risk(softmax(np.asarray(logits), axis=-1).mean(axis=0))
        wall = perf_counter()-start
        return dict(models=k, cohort_wall_seconds=wall, model_load_seconds=sum(loads),
                    amortised_ms_per_document=1000*wall/len(ids), **memory(0))

    def resident(k, parallel):
        workers = 2 if parallel else 1
        indices = [list(range(device, k, workers)) for device in range(workers)]
        for device in range(workers):
            torch.cuda.reset_peak_memory_stats(device)
        models, loads = {}, []
        for device, members in enumerate(indices):
            for index in members:
                models[index], elapsed = load(index, device)
                loads.append(elapsed)

        def chunk(batch, device):
            start = perf_counter()
            with torch.cuda.device(device), torch.inference_mode():
                logits = [forward(index, models[index], batch) for index in indices[device]]
            return logits, perf_counter()-start

        samples, active, overhead = [], [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for repeat in range(4):
                for batch in range(4 if repeat == 0 else len(ids)):
                    start = perf_counter()
                    if parallel:
                        outstanding = [pool.submit(chunk, batch, device) for device in range(workers)]
                        pieces = [task.result() for task in outstanding]
                    else:
                        pieces = [chunk(batch, 0)]
                    fusion_start = perf_counter()
                    risk(softmax(np.vstack([part for logits, _ in pieces for part in logits]), axis=-1).mean(axis=0))
                    end = perf_counter()
                    if repeat:
                        samples.append(end-start)
                        active.append(sum(elapsed for _, elapsed in pieces))
                        overhead.append(end-fusion_start)
        result = dict(models=k, mode='parallel_two_devices' if parallel else 'resident_serial',
                      load_seconds=sum(loads), **distribution(samples),
                      fusion_ms=float(1000*np.mean(overhead)),
                      sum_device_path_ms_per_document=float(1000*np.mean(active)),
                      per_device_memory=[memory(i) for i in range(workers)])
        models.clear()
        release()
        return result

    combined = [resident(k, False) for k in range(1, len(chosen)+1)]
    if devices == 2:
        combined.extend(resident(k, True) for k in range(2, len(chosen)+1))
    loading = [sequential_loading(k) for k in range(1, len(chosen)+1)]
    write_json(output/'timing-fixture.json',
               dict(hardware=torch.cuda.get_device_name(0), documents=len(ids), repeats=3,
                    batch_documents=1, warmup_documents=4, precision='BF16 autocast', pool=policy['pool'],
                    single=single, combined=combined, sequential_loading=loading,
                    source_encoding_with_read_seconds=encoding), compact=True)
    print(f'Measured {len(combined)} resident scenarios over {len(ids)} clean validation documents', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'evaluate', 'benchmark'))
    parser.add_argument('--root', type=Path, default=BASELINE)
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--devices', default=1, choices=(1, 2), type=int,
                        help='Idle devices in an existing allocation, for benchmark only')
    args = parser.parse_args()
    if args.action == 'benchmark':
        benchmark(args.root, args.output_root, args.devices)
    else:
        action = fit if args.action == 'fit' else transfer
        action(args.root, args.output_root)


if __name__ == '__main__':
    main()
