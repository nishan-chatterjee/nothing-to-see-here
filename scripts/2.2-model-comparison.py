#!/usr/bin/env python
"""Verify the frozen baseline and make paired SensDoc comparisons."""

import argparse
from collections import Counter
import importlib.util
from itertools import combinations
from pathlib import Path

import numpy as np

from sensdoc.data import (BASELINE, CONTEXTS, DATA, LABELS, PROTOCOLS, ROOT, SEEDS, STRATEGIES,
                          file_sha, fingerprint, read_json, write_json)
from sensdoc.publication import historical_artifact_paths
from sensdoc.scoring import (COST, PRIMARY_TRACK, configuration_key, evaluation_artifacts, metric_values,
                             scores, training_artifacts, validate_manifest, verified_prediction,
                             verify_frozen_selection)

OUTPUT = ROOT / 'outputs/baseline-analysis'
ANALYSIS_SEED = 2203
CORE = ('macro_f1', 'normalised_cost')
SUPPORTING = ('qwk', 'ucr', 'sucr')
MARGINS = {'macro_f1': .005, 'qwk': .01, 'sucr': .005, 'normalised_cost': .005}
NCLASS = len(LABELS)
DISTANCE = np.arange(NCLASS)[:, None] - np.arange(NCLASS)
COST_MATRIX = np.asarray(COST)


# Completed artifacts, checkpoints and stable document alignment

def encoder_stage():
    spec = importlib.util.spec_from_file_location('encoder_training', ROOT/'scripts/2.1-training-encoders.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def alignment(rows, ids, documents):
    by_id = {row['doc_id']: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != set(ids):
        raise ValueError('Prediction membership differs from the frozen split')
    ordered = [by_id[doc_id] for doc_id in ids]
    for row in ordered:
        source = documents[row['doc_id']]
        fields = ('label', 'language', 'source_split', 'group_id', 'text_sha256',
                  'original_cross_test_group', 'test_duplicate_group')
        if any(source[key] != row[key] for key in fields) or source['model'] != row['generator']:
            raise ValueError('Prediction metadata differs from the frozen split')
    return ordered


def verify_prediction_identity(payload, job, split, role, epoch, checkpoint=None):
    c = job['config']
    identity = job['identity']
    metadata = payload['metadata']
    expected = dict(run_id=job['run_id'], protocol=c['dataset_protocol'], model=c['model'],
                    representation=c['context'], seed=c['seed'], role=role, epoch=epoch,
                    split_sha256=identity['split_sha256'], training_fixture=False,
                    source_artifact_sha256=identity[f'{split}_sha256'],
                    configuration_sha256=fingerprint(c))
    if checkpoint is not None:
        expected['checkpoint_sha256'] = checkpoint
    for field, value in expected.items():
        if metadata[field] != value:
            raise ValueError(f'Prediction provenance differs for {field}')


def verify_reproduced_metrics(rows, reported):
    truth = [row['true_label_id'] for row in rows]
    probability = [row['probabilities'] for row in rows]
    if [LABELS[i] for i in np.argmax(probability, axis=1)] != [row['predicted_label'] for row in rows]:
        raise ValueError('Stored labels disagree with probability argmax')
    observed = scores(truth, probability)
    for name in ('accuracy', 'qwk', 'ordinal_mae', 'ordinal_mse', 'ucr', 'sucr', 'ocr',
                 'mean_realized_cost', 'nll', 'brier', 'ece'):
        if not np.isclose(observed[name], reported[name], atol=2e-6, rtol=2e-6):
            raise ValueError(f'Reproduced metric differs for {name}')
    if observed['confusion_matrix'] != reported['confusion_matrix'] or not np.isclose(
            observed['macro']['f1'], reported['macro']['f1'], atol=1e-10):
        raise ValueError('Reproduced confusion matrix or macro F1 differs')


def retained_artifacts(out, job, index, report, training_stage, hash_weights):
    retention = read_json(out/training_stage.RETENTION)
    primary_epoch = index['criteria'][PRIMARY_TRACK]['epoch']
    remove = {training_stage.LAST_STATE}
    if job['config']['dataset_protocol'] == 'original':
        for item in index['criteria'].values():
            if item['epoch'] != primary_epoch:
                remove.update((item['snapshot'], item['path']))
    intent = dict(schema_version=1, key=job['key'], protocol=job['config']['dataset_protocol'],
                  evaluation_plan_key=report['evaluation_plan_key'],
                  index_sha256=file_sha(out/'checkpoint-index.json'),
                  test_report_sha256=file_sha(out/'test-report.json'), remove=sorted(remove))
    if retention['state'] != 'complete' or retention['intent'] != intent:
        raise ValueError('Invalid completed checkpoint retention')
    if any((out/name).exists() or (out/name).is_symlink() for name in remove):
        raise ValueError('An artifact marked for removal still exists')
    training_stage.verify_weight_links(out, index, remove)
    weights = {item['snapshot']: item for item in index['criteria'].values() if item['snapshot'] not in remove}
    if hash_weights and any(file_sha(out/name) != item['weights_sha256'] for name, item in weights.items()):
        raise ValueError('Retained weight checksum differs')
    return len(weights), sum(item['size_bytes'] for item in weights.values())


def exported_metrics(details):
    return {**metric_values(details), **{name: details[name] for name in ('ordinal_mse', 'mean_normalized_realized_cost')},
            **{f'{name}_{quantity}': details[name][quantity]
               for name in ('restricted_to_public', 'confidential_to_public') for quantity in ('rate', 'count')}}


def context_strata(records, truth, families):
    """Keep aggregate denominators and metrics, including equal-family weighting."""
    probability = np.array([record['probabilities'] for record in records])
    length = np.array([record['reference_bert_tokens'] for record in records])
    chunks = np.array([record['chunk_count'] for record in records])
    coverage = np.array([record['content_coverage'] for record in records])
    bins = {
        'BERT reference tokens': np.select([length <= 512, length <= 1024, length <= 2048],
                                           ['≤512', '513–1,024', '1,025–2,048'], default='>2,048'),
        'Chunks': np.select([chunks == 1, chunks <= 3, chunks <= 7], ['1', '2–3', '4–7'], default='8+'),
        'Source coverage': np.select([coverage <= .5, coverage < 1],
                                       ['≤50%', '>50% to <100%'], default='100%'),
    }
    for field in ('language', 'generator', 'label', 'own_class_family', 'ambiguous_mentions',
                  'original_cross_test_group', 'test_duplicate_group', 'truncated'):
        bins[field] = np.array([str(row[field]) for row in records])
    _, inverse, counts = np.unique(families, return_inverse=True, return_counts=True)

    def row(mask, weights=None):
        classified = scores(truth[mask], probability[mask], weights=weights)
        return dict(documents=int(mask.sum()), families=len(np.unique(families[mask])),
                    accuracy=classified['accuracy'], macro_f1=classified['macro']['f1'],
                    ucr=classified['ucr'], sucr=classified['sucr'],
                    cost=classified['mean_realized_cost'])

    summary = {dimension: {value: row(values == value) for value in np.unique(values)}
               for dimension, values in bins.items()}
    return summary, row(np.ones(len(truth), dtype=bool), 1/counts[inverse])


def run_efficiency(train, evaluation, train_env, test_env, test_payload, track, status):
    epochs = train['history']
    total_docs = sum(epoch['documents'] for epoch in epochs)
    fitting_seconds = sum(epoch['train_seconds'] for epoch in epochs)
    batches = test_payload['batches']
    return dict(
        epochs=len(epochs), fitting_seconds=fitting_seconds, fitting_docs_per_second=total_docs/fitting_seconds,
        train_seconds=train['duration_seconds'], train_gpu_hours=status['train']['allocated_gpu_hours'],
        evaluate_seconds=evaluation['duration_seconds'], evaluate_gpu_hours=status['evaluate']['allocated_gpu_hours'],
        train_startup_seconds=train_env['startup_seconds'], eval_startup_seconds=test_env['startup_seconds'],
        validation_seconds=sum(e['validation']['seconds'] for e in epochs),
        checkpoint_save_seconds=sum(e['selection_save_seconds'] + e.get('last_save_seconds', 0.) for e in epochs),
        test_seconds=track['metrics']['seconds'], batch_forward_seconds=sum(batch['seconds'] for batch in batches),
        batch_forward_ms_per_doc=1000*sum(batch['seconds'] for batch in batches)/track['metrics']['support'],
        test_docs_per_second=track['metrics']['documents_per_second'],
        reload_seconds=track['reload_seconds'], weight_verify_seconds=track['verify_seconds'],
        train_gib=train['peak_gpu_allocated_bytes']/2**30, eval_gib=evaluation['peak_gpu_allocated_bytes']/2**30,
        params_millions=test_env['params']/1e6,
        tokens_per_doc=track['metrics']['processed_encoder_tokens']/track['metrics']['support'],
        chunks_per_doc=evaluation['coverage']['chunks']/evaluation['coverage']['documents'],
        coverage=evaluation['coverage']['mean_content_coverage'],
        truncation=evaluation['coverage']['truncation_rate'],
    )


def collect(root, *, hash_weights=False, canonical_paths=False):
    manifest = read_json(root/'experiment-manifest.json')
    validate_manifest(manifest)
    ledger = read_json(root/'_manifest-status.json')
    plan = read_json(root/'evaluation-plan.json')
    launch = read_json(root/'_launch-summary.json')
    ident = fingerprint(manifest)
    if ledger['manifest_sha256'] != ident or launch['manifest_sha256'] != ident or not launch['verified']:
        raise ValueError('Production manifest, ledger or launch summary disagree')
    jobs = manifest['jobs']
    paths = (historical_artifact_paths(root) if canonical_paths
             else {job['run_id']: root/job['relative_path'] for job in jobs})
    if set(ledger['runs']) != {j['run_id'] for j in jobs} or set(plan['runs']) != set(ledger['runs']):
        raise ValueError('Production ledger or evaluation plan membership differs')
    split_paths = {name: DATA/name/'split-manifest.json' for name in PROTOCOLS}
    splits = {name: read_json(path) for name, path in split_paths.items()}
    split_hashes = {name: file_sha(path) for name, path in split_paths.items()}
    ids = sorted(splits['clean']['partition_ids']['test'])
    if len(ids) != 816 or set(ids) != set(splits['original']['partition_ids']['test']):
        raise ValueError('The supplied test membership must match across protocols')
    reference = splits['clean']['documents']
    test_labels = np.array([LABELS.index(reference[doc_id]['label']) for doc_id in ids])
    families = np.array([reference[doc_id]['group_id'] for doc_id in ids])
    overlap = np.array([reference[doc_id]['original_cross_test_group'] for doc_id in ids], dtype=bool)
    partition_counts = {p: {k: len(v) for k, v in split['partition_ids'].items()} for p, split in splits.items()}
    if partition_counts != {'original': {'train': 2938, 'validation': 326, 'test': 816},
                            'clean': {'train': 2845, 'validation': 316, 'test': 816}}:
        raise ValueError('The supplied protocol counts differ from the frozen experiment')
    stage = encoder_stage()
    rows, actions = [], {}
    counts = Counter()
    for job in jobs:
        c = job['config']
        protocol, seed = c['dataset_protocol'], c['seed']
        config = configuration_key(c['model'], c['context'])
        state = ledger['runs'][job['run_id']]
        if any(state[phase]['state'] != 'complete' for phase in ('train', 'evaluate')):
            raise ValueError(f'Incomplete production run {protocol}/{config}/{seed}')
        if job['identity']['split_sha256'] != split_hashes[protocol] or c['loss'] != 'ce' or c['aggregation'] != 'mean-logits':
            raise ValueError('Production run differs from the frozen split or objective')
        split = splits[protocol]
        out = paths[job['run_id']]
        verify_frozen_selection(root, plan, job)
        index = training_artifacts(out, job)
        train = read_json(out/'train-report.json')
        test = evaluation_artifacts(out, job, index, plan)
        weights_count, weights_bytes = retained_artifacts(out, job, index, test, stage, hash_weights)
        counts.update({'runs': 1, 'weights': weights_count, 'weight_bytes': weights_bytes})
        counts[f'{protocol}_weights'] += weights_count
        counts['validation_checkpoints'] += len(index['criteria'])
        counts['test_tracks'] += len(test['results'])
        counts['validation_epochs'] += len(train['history'])
        counts['validation_rows'] += len(train['history'])*len(split['partition_ids']['validation'])
        counts['test_distinct_predictions'] += len({track['predictions'] for track in test['results'].values()})
        for entry in train['history']:
            artifact = entry['validation_predictions']
            prediction_path = out/artifact['file']
            payload = read_json(prediction_path)
            verify_prediction_identity(payload, job, 'train', 'validation', entry['epoch'])
            retained = verified_prediction(prediction_path, artifact, role='validation', key=job['key'], epoch=entry['epoch'])
            aligned = alignment(retained, split['partition_ids']['validation'], split['documents'])
            verify_reproduced_metrics(aligned, entry['validation'])

        all_tracks, cache = {}, {}
        for track, result in test['results'].items():
            if result['predictions'] not in cache:
                payload = read_json(out/result['predictions'])
                verify_prediction_identity(payload, job, 'test', 'test', result['epoch'], result['checkpoint_sha256'])
                records = alignment(payload['predictions'], ids, split['documents'])
                if not np.array_equal(test_labels, [row['true_label_id'] for row in records]):
                    raise ValueError('Paired test labels disagree')
                verify_reproduced_metrics(records, result['metrics'])
                cache[result['predictions']] = (payload, records)
                counts['test_rows'] += len(records)
                counts['chunk_test_rows'] += sum(bool(r.get('chunk_predictions')) for r in records)
            all_tracks[track] = dict(epoch=result['epoch'],
                                     metrics=exported_metrics(result['metrics']))
        primary = test['results'][PRIMARY_TRACK]
        payload, records = cache[primary['predictions']]
        actions[protocol, config, seed] = np.asarray([LABELS.index(row['predicted_label']) for row in records])
        strata, weighted = context_strata(records, test_labels, families)
        row = dict(protocol=protocol, configuration=config, model=c['model'], context=c['context'], seed=seed,
                   metrics=all_tracks[PRIMARY_TRACK]['metrics'], tracks=all_tracks,
                   strata=strata, family_weighted=weighted,
                   weights_bytes=weights_bytes, retained_weights=weights_count,
                   efficiency=run_efficiency(train, test, read_json(out/'train-environment.json'),
                                             read_json(out/'evaluate-environment.json'), payload, primary, state))
        rows.append(row)
        if len(rows) % 16 == 0:
            print(f'Verified {len(rows)}/{len(jobs)} baseline runs', flush=True)
    summary = dict(schema_version=1, manifest_sha256=ident, artifacts=dict(counts), splits=partition_counts,
                   genuine_oof=False, training_hardware='NVIDIA A40', hashes_all_weights=hash_weights,
                   job_elapsed_seconds=launch['elapsed_seconds'], allocated_gpu_hours=launch['allocated_gpu_hours'],
                   test_documents=len(ids), test_families=len(np.unique(families)), overlap_documents=int(overlap.sum()),
                   rows=rows)
    return summary, (test_labels, families, overlap, actions)


# Paired family bootstrap and group-wise randomisation

def grouped_counts(y, group_index, number_of_groups, predictions):
    result = np.zeros((number_of_groups, len(SEEDS), NCLASS, NCLASS), dtype=float)
    for seed, actions in enumerate(predictions):
        np.add.at(result[:, seed], (group_index, y, actions), 1)
    return result


def safe_ratio(numerator, denominator, missing=np.nan):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), missing, dtype=float),
                     where=denominator != 0)


def confusion_metrics(counts):
    """Return one value per replicate and seed before averaging across seeds."""
    mass = counts.sum(axis=(-2, -1))
    truth, predictions = counts.sum(axis=-1), counts.sum(axis=-2)
    diagonal = np.diagonal(counts, axis1=-2, axis2=-1)
    weighted_distance = (counts * DISTANCE**2).sum(axis=(-2, -1))
    expected = (truth[..., :, None] * predictions[..., None, :] * DISTANCE**2).sum(axis=(-2, -1))
    return dict(
        macro_f1=safe_ratio(2*diagonal, truth+predictions, 0).mean(axis=-1),
        normalised_cost=safe_ratio((counts*COST_MATRIX).sum(axis=(-2, -1)), mass * COST_MATRIX.max()),
        qwk=1-safe_ratio(weighted_distance*mass, expected),
        ucr=safe_ratio((counts * (DISTANCE > 0)).sum(axis=(-2, -1)), mass),
        sucr=safe_ratio((counts * (DISTANCE >= 2)).sum(axis=(-2, -1)), mass),
    )


def compare_counts(after, before, weights, swaps=None):
    draws = len(weights)
    group_count = len(after)
    before_point, after_point = before.sum(axis=0), after.sum(axis=0)
    dimensions = (draws, len(SEEDS), NCLASS, NCLASS)

    def apply(coefficients, values):
        return (coefficients @ values.reshape(group_count, -1)).reshape(dimensions)

    points_a, points_b = confusion_metrics(after_point), confusion_metrics(before_point)
    boot_a, boot_b = confusion_metrics(apply(weights, after)), confusion_metrics(apply(weights, before))
    null_a, null_b = {}, {}
    if swaps is not None:
        moves = apply(swaps, after-before)
        null_a, null_b = confusion_metrics(after_point-moves), confusion_metrics(before_point+moves)
    results = {}
    for key in (*CORE, *SUPPORTING):
        seeds = points_a[key] - points_b[key]
        distribution = (boot_a[key] - boot_b[key]).mean(axis=-1)
        valid = distribution[np.isfinite(distribution)]
        point, lower, upper = None, None, None
        if np.isfinite(seeds).all():
            point = float(seeds.mean())
        if len(valid):
            lower, upper = np.quantile(valid, [.025, .975]).tolist()
        result = dict(delta=point, seed_sd=float(seeds.std(ddof=1)) if point is not None else None,
                      ci95=[lower, upper], defined_draws=len(valid))
        if key in MARGINS and lower is not None:
            result['equivalence'] = {}
            for factor in (.5, 1., 2.):
                margin = factor * MARGINS[key]
                state = ('equivalent' if lower >= -margin and upper <= margin else
                         'above_band' if lower > margin else 'below_band' if upper < -margin else 'inconclusive')
                result['equivalence'][str(factor)] = state
        if swaps is not None and point is not None:
            randomised = np.abs((null_a[key] - null_b[key]).mean(axis=-1))
            defined = np.isfinite(randomised)
            result['p_raw'] = float((1 + np.sum(randomised[defined] >= abs(point)-1e-14))/(1 + defined.sum()))
        results[key] = result
    return results


def holm(entries):
    ordered = sorted((metric for metric in entries if 'p_raw' in metric), key=lambda metric: metric['p_raw'])
    previous = 0.
    for index, metric in enumerate(ordered):
        previous = min(1., max(previous, (len(ordered) - index)*metric['p_raw']))
        metric['p_holm'] = previous


def planned_pairs():
    matrix = [(m, c) for m, contexts in CONTEXTS.items() for c in contexts]
    protocols = [(('clean', configuration_key(m, c)), ('original', configuration_key(m, c))) for m, c in matrix]
    controls = [(('clean', configuration_key(m, c)), ('clean', configuration_key(m, 'truncated')))
                for m, c in matrix if c != 'truncated']
    segments = [(('clean', configuration_key(m, a)), ('clean', configuration_key(m, b)))
                for m, contexts in CONTEXTS.items() for a, b in combinations([c for c in contexts if c in STRATEGIES], 2)]
    return dict(protocol=protocols, clean_vs_truncated=controls, clean_segmentation=segments)


def cohort_comparisons(cohort, draws):
    truth, family, overlap, actions = cohort
    rng = np.random.default_rng(ANALYSIS_SEED)
    by_panel = {}
    for panel, mask in (('all', np.ones(len(truth), dtype=bool)), ('overlap', overlap), ('other', ~overlap)):
        groups, inverse = np.unique(family[mask], return_inverse=True)
        if not len(groups):
            by_panel[panel] = {'documents': 0, 'families': 0, 'comparisons': []}
            continue
        weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws).astype(float)
        swaps = rng.integers(2, size=(draws, len(groups)), dtype=np.int8).astype(float) if panel == 'all' else None
        table = {}
        for name, pairs in planned_pairs().items():
            if panel != 'all' and name != 'protocol':
                continue
            table[name] = []
            for right, left in pairs:
                counts = [grouped_counts(truth[mask], inverse, len(groups),
                                         [actions[(*pair, seed)][mask] for seed in SEEDS]) for pair in (right, left)]
                table[name].append(dict(after=list(right), before=list(left),
                                        metrics=compare_counts(*counts, weights, swaps)))
            if swaps is not None:
                for outcomes in (CORE, SUPPORTING):
                    holm([row['metrics'][outcome] for row in table[name] for outcome in outcomes])
        by_panel[panel] = dict(documents=int(mask.sum()), families=len(groups), comparisons=table)
    return dict(schema_version=1, draws=draws, seed=ANALYSIS_SEED, provisional_margins=MARGINS,
                panels=by_panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'analyse'))
    parser.add_argument('--root', type=Path, default=BASELINE, help='Completed baseline artifact root')
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--draws', type=int, default=5000)
    parser.add_argument('--hash-weights', action='store_true', help='Rehash every retained checkpoint; reads about 155 GiB')
    parser.add_argument('--canonical-paths', action='store_true',
                        help='Read the frozen artifacts through their verified bundle aliases')
    args = parser.parse_args()
    if args.draws < 2000:
        parser.error('Use at least 2,000 resampling draws')
    report, cohort = collect(args.root, hash_weights=args.hash_weights, canonical_paths=args.canonical_paths)
    write_json(args.output_root/'baseline-inventory.json', report, compact=True)
    if args.action == 'analyse':
        contrasts = cohort_comparisons(cohort, args.draws)
        write_json(args.output_root/'paired-comparisons.json', contrasts, compact=True)
    print(f'Verified {report["artifacts"]["runs"]} complete runs over {report["test_families"]} test families.', flush=True)


if __name__ == '__main__':
    main()
