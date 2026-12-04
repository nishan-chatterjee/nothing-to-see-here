"""Document scoring, prediction provenance, validation selection and paired analysis."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .data import CONTEXTS, DATA, LABELS, MODELS, PROTOCOLS, SEEDS, STRATEGIES, file_sha, fingerprint, read_json, write_json


# Document metrics and group-aware comparisons.

CLASSES = tuple(range(len(LABELS)))
COST = [[abs(i-j)**2 * (3 if j < i else 1) for j in CLASSES] for i in CLASSES]

CHECKPOINTS = {'macro-f1': 'best-model-validation-macro-f1.pt',
               'loss': 'best-model-validation-loss.pt', 'cost': 'best-model-validation-cost.pt'}
RETENTION_POLICY = {'version': 1, 'original_distinct_weights': 'macro-f1',
                    'clean_distinct_weights': 'all-selected', 'resume_until': 'verified-evaluation'}


def job_for(config, identity):
    key = fingerprint({'config': config, 'identity': identity})
    run_id = f'epochs-{config["epochs"]}-seed-{config["seed"]}-loss-{config["loss"]}-{key[:16]}'
    prefix = (config['dataset_protocol'], config['model'], config['context'])
    if 'experiment_family' in config:
        run_id = f'epochs-{config["epochs"]}-seed-{config["seed"]}-{key[:16]}'
        if 'partition' in config:
            part = config['partition']
            prefix = ('refits', *prefix[1:]) if part == 'refit' else ('folds', part, *prefix[1:])
        prefix = (*prefix, config['bundle'])
    return {'run_id': run_id, 'key': key, 'config': config, 'identity': identity,
            'relative_path': str(Path(*prefix) / run_id), 'expected_stages': ['train', 'evaluate']}


def validate_manifest(manifest):
    expected = {(p, model, context, seed) for p in PROTOCOLS
                for model in MODELS for context in CONTEXTS[model] for seed in SEEDS}
    seen, keys, paths = set(), set(), set()
    for entry in manifest['jobs']:
        c = entry['config']
        item = (c['dataset_protocol'], c['model'], c['context'], c['seed'])
        if item not in expected or item in seen:
            raise ValueError(f'Unexpected or duplicate configuration: {item}')
        if job_for(c, entry['identity']) != entry:
            raise ValueError(f'Inconsistent run identity: {item}')
        if c['batch_size'] * c['gradient_accumulation_steps'] != 8:
            raise ValueError(f'Unexpected effective document batch: {item}')
        seen.add(item)
        keys.add(entry['key'])
        paths.add(entry['relative_path'])
    if (seen != expected or len(keys) != 96 or len(paths) != 96 or manifest['schema_version'] != 2
            or manifest.get('checkpoint_retention') != RETENTION_POLICY):
        raise ValueError('Expected 96 unique production runs')


def evaluation_identity(plan, job):
    signature = {'schema_version': plan['schema_version'], 'primary': plan['primary'],
                 'tracks': plan['tracks'], 'run': plan['runs'][job['run_id']]}
    if plan['schema_version'] == 2:
        signature['validation_selection'] = plan['validation_selections'][job['config']['dataset_protocol']]
    return fingerprint(signature)


ECE_BINS = 15


def divide(num, den):
    return float(num / den) if den else None


def scores(y, probabilities, *, log_probs=None, decisions=None, weights=None):
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (len(y), len(LABELS)) or not len(y) or not np.isfinite(p).all():
        raise ValueError('Expected finite four-class probabilities for each document')
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6) or not np.isin(y, CLASSES).all():
        raise ValueError('Invalid probabilities or supplied labels')
    pred = p.argmax(axis=1) if decisions is None else np.asarray(decisions, dtype=int)
    if pred.shape != y.shape or not np.isin(pred, (*CLASSES, 4)).all():
        raise ValueError('Expected one class or explicit abstention (4) per document')
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != y.shape or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Expected strictly positive document weights')

    def rate(mask, group=None):
        group = np.ones(len(y), dtype=bool) if group is None else group
        return divide(weights[mask & group].sum(), weights[group].sum())

    known = pred != 4
    error = y - pred
    matrix = np.zeros((4, 5 if not known.all() else 4), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    true_prob = p[np.arange(len(y)), y]
    true_log = np.log(np.clip(true_prob, np.finfo(float).tiny, 1)) if log_probs is None else np.asarray(log_probs)[np.arange(len(y)), y]
    confidence, correct = p.max(axis=1), p.argmax(axis=1) == y
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    reliability, ece = [], 0.0
    for i in range(ECE_BINS):
        mask = bins == i
        mass = weights[mask].sum()
        avg_confidence = divide(np.dot(weights[mask], confidence[mask]), mass)
        accuracy = divide(weights[mask & correct].sum(), mass)
        if mass:
            ece += mass / weights.sum() * abs(accuracy - avg_confidence)
        reliability.append(dict(lower=i / ECE_BINS, upper=(i + 1) / ECE_BINS,
                                count=int(mask.sum()), accuracy=accuracy, confidence=avg_confidence))

    def prf(average):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, pred, labels=CLASSES, average=average, zero_division=0, sample_weight=weights)
        return precision, recall, f1

    p_class, r_class, f_class = prf(None)
    qwk = None
    if known.all() and len(set(y) | set(pred)) > 1:
        qwk = float(cohen_kappa_score(y, pred, labels=CLASSES, weights='quadratic', sample_weight=weights))
    realized = np.asarray(COST)[y[known], pred[known]]
    raw_cost = float(np.average(realized, weights=weights[known])) if known.all() else None
    restricted_public = (y == 3) & (pred == 0)
    confidential_public = (y == 2) & (pred == 0)
    result = {
        'support': len(y), 'accuracy': rate(y == pred), 'coverage': rate(known),
        'per_class': {name: {'precision': float(p_class[i]), 'recall': float(r_class[i]), 'f1': float(f_class[i]),
                             'support': int((y == i).sum()), 'underclassification_rate': rate(known & (error > 0), y == i)}
                      for i, name in enumerate(LABELS)},
        'confusion_matrix': matrix.tolist(),
        'confusion_matrix_normalized': [[divide(value, row.sum()) for value in row] for row in matrix],
        'qwk': qwk, 'ordinal_mae': float(np.average(abs(error), weights=weights)) if known.all() else None,
        'ordinal_mse': float(np.average(error**2, weights=weights)) if known.all() else None,
        'adjacent_error_rate': rate(known & (abs(error) == 1)), 'multilevel_error_rate': rate(known & (abs(error) >= 2)),
        'ucr': rate(known & (error > 0)), 'sucr': rate(known & (error >= 2)), 'ocr': rate(known & (error < 0)),
        'mean_realized_cost': raw_cost, 'mean_normalized_realized_cost': None if raw_cost is None else raw_cost / 27,
        'restricted_recall': rate(pred == 3, y == 3), 'confidential_recall': rate(pred == 2, y == 2),
        'high_sensitivity_ucr': rate(known & (error > 0), y >= 2),
        'restricted_to_public': {'count': int(restricted_public.sum()), 'rate': rate(restricted_public, y == 3)},
        'confidential_to_public': {'count': int(confidential_public.sum()), 'rate': rate(confidential_public, y == 2)},
        'thresholds': {LABELS[t]: {'precision': rate(y >= t, known & (pred >= t)),
                                   'recall': rate(known & (pred >= t), y >= t)}
                       for t in (1, 2)},
        'nll': float(-np.average(true_log, weights=weights)),
        'brier': float(np.average(np.sum((p - np.eye(4)[y])**2, axis=1), weights=weights)),
        'ece': ece, 'reliability': reliability,
    }
    for average in ('macro', 'micro', 'weighted'):
        result[average] = dict(zip(('precision', 'recall', 'f1'), map(float, prf(average))))
    return result


WORD_FAMILIES = {
    'public': r'\b(?:public\w*|publiqu\w*)\b',
    'internal': r'\b(?:internal\w*|interne(?:s|ment)?|internaux)\b',
    'confidential': r'\bconfiden\w*\b',
    'restricted': r'\b(?:restrict\w*|restrein\w*)\b',
}


def paired_group_bootstrap(y, predictions_a, predictions_b, groups, *, draws=2000, seed=42):
    """Paired macro-F1 difference with accepted groups as sampling units."""
    truth, a, b = [np.asarray(x, dtype=int) for x in (y, predictions_a, predictions_b)]
    if not len(truth) or not (truth.shape == a.shape == b.shape == np.asarray(groups).shape):
        raise ValueError('Expected paired labels, predictions and group IDs')
    if any(not np.isin(x, CLASSES).all() for x in (truth, a, b)) or draws < 1:
        raise ValueError('Bootstrap requires known categorical decisions and positive draw count')
    keys, inverse = np.unique(groups, return_inverse=True)
    if len(keys) < 2:
        raise ValueError('Bootstrap requires at least two groups')
    resample = np.random.default_rng(seed).multinomial(
        len(keys), np.full(len(keys), 1 / len(keys)), size=draws)

    def macro_f1(confusion):
        diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
        total = confusion.sum(axis=-2) + confusion.sum(axis=-1)
        return np.divide(2 * diagonal, total, out=np.zeros_like(total, dtype=float), where=total > 0).mean(axis=-1)

    def compute(pred):
        by_group = np.zeros((len(keys), 4, 4), dtype=int)
        np.add.at(by_group, (inverse, truth, pred), 1)
        counts = resample @ by_group.reshape(len(keys), 16)
        return macro_f1(by_group.sum(axis=0)), macro_f1(counts.reshape(draws, 4, 4))

    point_a, sample_a = compute(a)
    point_b, sample_b = compute(b)
    low, high = np.percentile(sample_a - sample_b, [2.5, 97.5])
    return {'groups': len(keys), 'documents': len(truth), 'draws': draws,
            'difference': float(point_a - point_b), 'lower95': float(low), 'upper95': float(high)}


# Prediction artifacts and lineage checks.

RECONSTRUCTION_ATOL = 1e-5
RECONSTRUCTION_RTOL = 1e-5
SCHEMA = 2


def prediction_rows(path):
    payload = read_json(path)
    return payload if isinstance(payload, list) else payload['predictions']


def softmax(values):
    p = np.exp(values - values.max(axis=-1, keepdims=True))
    return p/p.sum(axis=-1, keepdims=True)


def verify_chunk_pool(chunks, row, probabilities, metadata):
    aggregation = metadata['aggregation']
    raw = np.asarray([item['logits'] for item in chunks], dtype=np.float64)
    if aggregation == 'mean-logits':
        return np.allclose(raw.mean(axis=0), row['logits'], rtol=RECONSTRUCTION_RTOL, atol=RECONSTRUCTION_ATOL)
    if aggregation == 'hierarchical-attention':
        return True  # Replay requires the checkpoint and chunk hidden states.
    if aggregation == 'attention':
        weights = np.array([item['attention_weight'] for item in chunks])
        target = weights @ raw
        return ((weights >= 0).all() and np.isclose(weights.sum(), 1)
                and np.allclose(target, row['logits'], rtol=RECONSTRUCTION_RTOL, atol=RECONSTRUCTION_ATOL))
    params = metadata['aggregation_parameters']
    if aggregation == 'smooth-evidence':
        beta = params['beta']
        logp = raw - np.logaddexp.reduce(raw, axis=1, keepdims=True)
        evidence = (np.logaddexp.reduce(beta*logp, axis=0) - np.log(len(raw)))/beta
        return np.allclose(softmax(evidence), probabilities, rtol=RECONSTRUCTION_RTOL, atol=RECONSTRUCTION_ATOL)
    if aggregation not in ('ordinal-mean', 'ordinal-max'):
        return False
    thresholds = np.array([item['ordinal_cumulative_probabilities'] for item in chunks])
    pooled = thresholds.mean(axis=0) if aggregation == 'ordinal-mean' else thresholds.max(axis=0)
    def classes(q):
        x = np.maximum(-np.diff(q, axis=-1, prepend=1, append=0), params['probability_floor'])
        return x/x.sum(axis=-1, keepdims=True)
    return (thresholds.shape == (len(chunks), 3) and np.isfinite(thresholds).all()
            and ((thresholds >= 0) & (thresholds <= 1)).all() and (np.diff(thresholds, axis=1) <= 0).all()
            and np.allclose(pooled, row['ordinal_cumulative_probabilities'], atol=RECONSTRUCTION_ATOL)
            and np.allclose(classes(thresholds), softmax(raw), atol=RECONSTRUCTION_ATOL)
            and np.allclose(classes(pooled), probabilities, atol=RECONSTRUCTION_ATOL))


def validate_predictions(payload, *, ids=None, role=None, key=None):
    rows = payload['predictions']
    metadata = payload['metadata']
    if (payload['schema_version'] != SCHEMA or metadata['label_order'] != list(LABELS)
            or metadata['role'] not in ('validation', 'test', 'fixture-evaluation', 'oof', 'assessment', 'test-transfer')
            or metadata['role'] == 'fixture-evaluation' and not metadata['training_fixture']
            or role is not None and role != metadata['role']
            or key is not None and key != metadata['key']):
        raise ValueError('Prediction artifact identity, role or label order differs')
    observed = [row['doc_id'] for row in rows]
    if not rows or len(set(observed)) != len(rows) or ids is not None and list(ids) != observed:
        raise ValueError('Prediction document IDs are missing, repeated or out of order')
    logits = np.asarray([row['logits'] for row in rows], dtype=np.float64)
    probabilities = np.asarray([row['probabilities'] for row in rows], dtype=np.float64)
    if (logits.shape != (len(rows), len(LABELS)) or not np.isfinite(logits).all()
            or probabilities.shape != logits.shape or not np.isfinite(probabilities).all()):
        raise ValueError('Expected finite four-class logits and probabilities')
    reconstructed = np.exp(logits - logits.max(axis=1, keepdims=True))
    reconstructed /= reconstructed.sum(axis=1, keepdims=True)
    if not np.allclose(probabilities, reconstructed, rtol=RECONSTRUCTION_RTOL, atol=1e-7):
        raise ValueError('Logits and probabilities fail finite softmax reconstruction')
    chunked = metadata['representation'] in STRATEGIES
    timings = payload['batches']
    if (sum(batch['documents'] for batch in timings) != len(rows)
            or sum(batch['processed_encoder_tokens'] for batch in timings) !=
            sum(row['processed_encoder_tokens'] for row in rows)):
        raise ValueError('Inference batches differ from document or token totals')
    batches = {batch['index']: batch for batch in timings}
    if list(batches) != list(range(len(timings))) or any(
        not np.isfinite(batch['seconds']) or batch['seconds'] < 0 for batch in timings
    ):
        raise ValueError('Invalid inference batch timing')
    wanted_batches = [batch['index'] for batch in timings for _ in range(batch['documents'])]
    if wanted_batches != [row['batch_index'] for row in rows]:
        raise ValueError('Prediction rows do not follow inference batch order')
    for index, row in enumerate(rows):
        if (row['role'] != metadata['role'] or row['true_label_id'] not in range(len(LABELS))
                or row['label'] != LABELS[row['true_label_id']]
                or row['predicted_label'] != LABELS[int(logits[index].argmax())]
                or row['source_split'] not in ('train', 'test') or not row['group_id'] or not row['text_sha256']
                or metadata['training_fixture'] and row['source_split'] != 'train'
                or not metadata['training_fixture'] and row['source_split'] != (
                    'test' if metadata['role'] in ('test', 'test-transfer') else 'train')):
            raise ValueError(f'Role, label or source identity differs for {row["doc_id"]}')
        if not (0 <= row['covered_source_tokens'] <= row['original_content_tokens']
                <= row['original_encoder_tokens'] and row['processed_encoder_tokens'] > 0):
            raise ValueError(f'Invalid source and encoder token accounting for {row["doc_id"]}')
        chunks = row.get('chunk_predictions')
        if chunked:
            if not chunks or len(chunks) != row['chunk_count']:
                raise ValueError(f'Missing chunk logits for {row["doc_id"]}')
            raw_chunks = np.asarray([chunk['logits'] for chunk in chunks])
            spans = [chunk['source_characters'] for chunk in chunks]
            if (raw_chunks.shape != (len(chunks), len(LABELS)) or not np.isfinite(raw_chunks).all()
                    or not verify_chunk_pool(chunks, row, probabilities[index], metadata)
                    or [chunk['index'] for chunk in chunks] != list(range(len(chunks)))
                    or spans[0][0] != 0 or spans[-1][1] != row['source_characters']
                    or any(start >= end for start, end in spans)
                    or any(left[1] != right[0] for left, right in zip(spans, spans[1:]))
                    or sum(chunk['encoder_tokens'] for chunk in chunks) != row['processed_encoder_tokens']):
                raise ValueError(f'Chunk logits, order or source offsets differ for {row["doc_id"]}')
        else:
            start, end = row['processed_character_span']
            if chunks is not None or not 0 <= start <= end <= row['source_characters'] or row['chunk_count'] != 1:
                raise ValueError(f'Invalid single-sequence span for {row["doc_id"]}')
    return rows


def save_predictions(path, job, rows, batches, *, role, epoch, checkpoint_sha256=None, fixture=False):
    c = job['config']
    metadata = {
        'key': job['key'], 'run_id': job['run_id'], 'protocol': c['dataset_protocol'], 'model': c['model'],
        'representation': c['context'], 'seed': c['seed'], 'role': role, 'epoch': epoch,
        'checkpoint_sha256': checkpoint_sha256, 'run_configuration': 'run-config.json',
        'split_sha256': job['identity']['split_sha256'],
        'source_artifact_sha256': job['identity']['test_sha256' if role in ('test', 'test-transfer') else 'train_sha256'],
        'chunk_config_sha256': job['identity'].get('chunk_config_sha256'),
        'model_and_tokenizer_sha256': job['identity']['model'].get('sha256'),
        'configuration_sha256': fingerprint(c),
        'label_order': list(LABELS), 'aggregation': c['aggregation'], 'inference': 'deterministic-eval-argmax',
        'calibration': 'uncalibrated', 'precision': c['precision'], 'logits_storage': 'float32 round-trip JSON',
        'training_fixture': fixture, 'document_batch_size': c['batch_size'],
        'token_accounting': {
            'encoder_tokens': 'Unpadded, with special tokens per sequence, repeated across chunks',
            'original_content_tokens': 'Whole-source tokenisation excluding special tokens',
            'covered_source_tokens': 'Unique source content tokens. Full source counted once for exact chunks',
            'characters': 'Half-open source range for each chunk or the single processed span',
        },
        'reconstruction_tolerance': {'atol': RECONSTRUCTION_ATOL, 'rtol': RECONSTRUCTION_RTOL},
        'batch_timing': 'Model forward through transfer to host for the batch. No standalone-document latency measurement.',
    }
    if 'experiment_family' in c:
        metadata.update(experiment_family=c['experiment_family'], bundle=c['bundle'], head=c['head_type'],
                        loss=c['loss'], partition=c.get('partition'), aggregation_parameters=c['aggregation_parameters'],
                        partition_design_sha256=job['identity'].get('partition_design_sha256'))
    artifact = {'schema_version': SCHEMA, 'metadata': metadata, 'batches': batches, 'predictions': rows}
    validate_predictions(artifact, role=role, key=job['key'])
    write_json(path, artifact, compact=True)
    return {'file': path.name, 'sha256': file_sha(path), 'bytes': path.stat().st_size}


def verified_prediction(path, expected, *, ids=None, role=None, key=None, epoch=None, weights=None):
    if (Path(expected['file']).name != expected['file'] or path.name != expected['file']
            or file_sha(path) != expected['sha256']):
        raise ValueError(f'Prediction artifact file or checksum differs: {path}')
    payload = read_json(path)
    if (epoch is not None and payload['metadata']['epoch'] != epoch
            or weights is not None and payload['metadata']['checkpoint_sha256'] != weights):
        raise ValueError(f'Prediction artifact epoch differs: {path}')
    return validate_predictions(payload, ids=ids, role=role, key=key)


# Validation-only configuration selection.

PRIMARY_TRACK = 'macro-f1'
TRACKS = ('macro-f1', 'loss', 'cost')
CRITERIA = {
    'conventional': ('macro_f1', 'max', 'mean_realized_cost', 'min'),
    'probabilistic': ('nll', 'min', 'macro_f1', 'max'),
    'ordinal': ('qwk', 'max', 'mean_realized_cost', 'min'),
    'security': ('mean_realized_cost', 'min', 'macro_f1', 'max'),
    'efficient': ('seconds_per_document', 'min', 'macro_f1', 'max'),
}


def configuration_key(model, context):
    return f'{model}/{context}'


def metric_values(metrics):
    result = {f'{average}_{key}': metrics.get(average, {}).get(key)
              for average in ('macro', 'micro', 'weighted') for key in ('precision', 'recall', 'f1')}
    result.update({name: metrics.get(name) for name in (
        'accuracy', 'qwk', 'ordinal_mae', 'nll', 'brier', 'ece', 'ucr', 'sucr', 'ocr',
        'high_sensitivity_ucr', 'mean_realized_cost', 'documents_per_second', 'processed_encoder_tokens')})
    for label in ('confidential', 'restricted'):
        for statistic in ('precision', 'recall', 'f1'):
            result[f'{label}_{statistic}'] = metrics.get('per_class', {}).get(label, {}).get(statistic)
    for statistic in ('precision', 'recall'):
        result[f'at_least_confidential_{statistic}'] = metrics.get('thresholds', {}).get('confidential', {}).get(statistic)
    result['seconds_per_document'] = (
        metrics['seconds'] / metrics['support'] if metrics.get('seconds') is not None and metrics.get('support') else None)
    return result


def summarize_seeds(seed_rows):
    result = {}
    if seed_rows:
        for name in seed_rows[0]:
            values = [row[name] for row in seed_rows if row[name] is not None and math.isfinite(row[name])]
            result[name] = {'mean': mean(values) if values else None,
                            'sample_sd': stdev(values) if len(values) > 1 else None, 'n': len(values)}
    return result


def mean_metric(summary, key, required_seeds=len(SEEDS)):
    metric = summary[key]
    return metric['mean'] if metric['n'] == required_seeds else None


def rank(summary, rule, required_seeds=len(SEEDS)):
    first, first_goal, second, second_goal = rule

    def value(metric, goal):
        return math.inf if metric is None else (-metric if goal == 'max' else metric)

    return sorted(
        (key for key, stats in summary.items() if mean_metric(stats, first, required_seeds) is not None),
        key=lambda key: (value(mean_metric(summary[key], first, required_seeds), first_goal),
                         value(mean_metric(summary[key], second, required_seeds), second_goal), key),
    )


def pareto_frontier(summary, required_seeds=len(SEEDS)):
    points = {}
    for key, stats in summary.items():
        f1, cost = (mean_metric(stats, name, required_seeds) for name in ('macro_f1', 'mean_realized_cost'))
        if f1 is not None and cost is not None:
            points[key] = (f1, cost)
    return sorted(key for key, (f1, cost) in points.items() if not any(
        alt_f1 >= f1 and alt_cost <= cost and (alt_f1 > f1 or alt_cost < cost)
        for alt_f1, alt_cost in points.values()))


def build_selection(protocol, per_run, *, fixture_cohort=None):
    """Rank the complete production grid, or an explicitly frozen fixture cohort."""
    expected = (fixture_cohort if fixture_cohort is not None else
                {(configuration_key(model, context), seed)
                 for model, contexts in CONTEXTS.items() for context in contexts for seed in SEEDS})
    seeds = sorted({seed for _, seed in expected}) if fixture_cohort is not None else SEEDS
    indexed = {}
    split_hashes = set()
    for entry in per_run:
        cfg = entry['configuration'], entry['seed']
        if cfg not in expected or cfg in indexed or set(entry['tracks']) != set(TRACKS):
            raise ValueError(f'Unexpected validation entry for {protocol}: {cfg}')
        indexed[cfg] = entry
        split_hashes.add(entry['split_sha256'])
    if set(indexed) != expected or len(split_hashes) != 1:
        raise RuntimeError(f'{protocol} selection needs all {len(expected)} aligned validation results '
                           f'({len(indexed)} available)')
    aggregate, rankings, frontiers = {}, {}, {}
    for track in TRACKS:
        aggregate[track] = {key: summarize_seeds([indexed[key, seed]['tracks'][track]['metrics'] for seed in seeds])
                            for key in sorted({key for key, _ in expected})}
        rankings[track] = {category: rank(aggregate[track], rule, len(seeds)) for category, rule in CRITERIA.items()}
        frontiers[track] = pareto_frontier(aggregate[track], len(seeds))
    return {
        'schema_version': 1, 'protocol': protocol, 'partition': 'validation', 'primary_track': PRIMARY_TRACK,
        'seed_order': list(seeds), 'split_sha256': split_hashes.pop(),
        'allowed_configurations': sorted({key for key, _ in expected}),
        'selection_rules': {key: list(rule) + ['configuration ID, ascending'] for key, rule in CRITERIA.items()},
        'pareto_rule': 'Maximise macro F1 and minimise mean realised cost. Dominance requires a strict improvement in at least one.',
        'efficiency_definition': 'Validation elapsed seconds per document at the configured batch size and hardware',
        'per_run': [indexed[key] for key in sorted(indexed)],
        'aggregate': aggregate, 'rankings': rankings, 'pareto': frontiers,
        'winners': {track: {category: values[0] if values else None for category, values in ranked.items()}
                    for track, ranked in rankings.items()},
    }


def freeze_selection(root, protocol, jobs, data=DATA, *, fixture_manifest=None):
    split_path = data / protocol / 'split-manifest.json'
    fixture = fixture_manifest is not None
    validation_ids = None if fixture else read_json(split_path)['partition_ids']['validation']
    split_hash = file_sha(split_path)
    entries = []
    for job in jobs:
        path = root / job['relative_path']
        report = read_json(path / 'train-report.json')
        index_path = path / 'checkpoint-index.json'
        index = read_json(index_path)
        config = job['config']
        if job['identity']['split_sha256'] != split_hash or report.get('fixture') is not fixture:
            raise ValueError(f'Configuration selection requires validation on the frozen split: {path}')
        ids = job['config']['smoke_fixture']['validation_ids'] if fixture else validation_ids
        history = {epoch['epoch']: epoch for epoch in report['history']}
        for item in index['criteria'].values():
            epoch = history[item['epoch']]
            verified_prediction(path / item['predictions'], epoch['validation_predictions'],
                                ids=ids, role='validation', key=job['key'], epoch=item['epoch'],
                                weights=item['weights_sha256'])
        entries.append({
            'run_id': job['run_id'], 'key': job['key'], 'seed': config['seed'],
            'configuration': configuration_key(config['model'], config['context']),
            'split_sha256': job['identity']['split_sha256'], 'index_sha256': file_sha(index_path),
            'tracks': {track: {'epoch': item['epoch'], 'metrics': metric_values(history[item['epoch']]['validation'])}
                       for track, item in index['criteria'].items()},
        })
    cohort = ({(configuration_key(c['model'], c['context']), c['seed'])
               for job in fixture_manifest['jobs']
               if (c := job['config'])['dataset_protocol'] == protocol} if fixture else None)
    payload = build_selection(protocol, entries, fixture_cohort=cohort)
    if fixture:
        payload['fixture_manifest_sha256'] = fingerprint(fixture_manifest)
    filename = f'validation-selection-{protocol}.json'
    artifact = root / filename
    if artifact.exists():
        if read_json(artifact) != payload:
            raise ValueError(f'Frozen validation configuration results changed: {artifact}')
    else:
        write_json(artifact, payload, compact=True)
    return {'file': filename, 'sha256': file_sha(artifact)}


def verify_frozen_selection(root, plan, job):
    protocol = job['config']['dataset_protocol']
    expected_name = f'validation-selection-{protocol}.json'
    link = plan.get('validation_selections', {}).get(protocol, {})
    if link.get('file') != expected_name:
        raise ValueError('Test access requires a frozen validation-only configuration selection')
    path = root / expected_name
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != link['sha256']:
        raise ValueError('Frozen validation configuration selection checksum differs')
    selection = json.loads(raw)
    if (selection['protocol'] != protocol or selection['partition'] != 'validation'
            or selection['split_sha256'] != job['identity']['split_sha256']
            or selection.get('fixture_manifest_sha256') != plan.get('fixture_manifest_sha256')
            or ('smoke_fixture' in job['config']) != ('fixture_manifest_sha256' in selection)):
        raise ValueError('Frozen validation configuration selection identity differs')
    entry = next((entry for entry in selection['per_run'] if entry['run_id'] == job['run_id']), None)
    chosen = plan['runs'].get(job['run_id'])
    if entry is None or chosen != {'key': entry['key'], 'index_sha256': entry['index_sha256']}:
        raise ValueError('This run has no matching checkpoint index in the frozen validation selection')


# Verified checkpoint and evaluation reports.

def snapshot_name(epoch):
    if type(epoch) is not int or epoch < 1:
        raise ValueError(f'Invalid checkpoint epoch: {epoch!r}')
    return f'.best-epoch-{epoch}.pt'


def verified_report(out, job, name):
    report = read_json(out/name)
    if (report.get('key') != job['key'] or report.get('completed') is not True
            or read_json(out/'run-config.json')['job'] != job):
        raise ValueError(f'Invalid completed result identity: {out}/{name}')
    return report


def training_artifacts(out, job):
    report = verified_report(out, job, 'train-report.json')
    index_path = out/'checkpoint-index.json'
    index = read_json(index_path)
    if (index['key'] != job['key'] or set(index['criteria']) != set(CHECKPOINTS)
            or report['checkpoint_index_sha256'] != file_sha(index_path)):
        raise ValueError(f'Invalid completed checkpoint selection: {out}')
    epochs = {}
    for criterion, item in index['criteria'].items():
        epoch = item['epoch']
        signature = item['weights_sha256'], item['size_bytes']
        if (item['path'] != CHECKPOINTS[criterion] or item['snapshot'] != snapshot_name(epoch)
                or item['predictions'] != f'validation-predictions-epoch-{epoch}.json'
                or epochs.setdefault(epoch, signature) != signature
                or file_sha(out/item['predictions']) != item['predictions_sha256']):
            raise ValueError(f'Invalid checkpoint or validation predictions: {out}/{criterion}')
    if report.get('schema_version') == 2:
        history = report['history']
        if [entry['epoch'] for entry in history] != list(range(1, len(history) + 1)):
            raise ValueError(f'Missing or repeated epoch in training history: {out}')
        for entry in history:
            epoch = entry['epoch']
            artifact = entry['validation_predictions']
            path = out / f'validation-predictions-epoch-{epoch}.json'
            if artifact['file'] != path.name or file_sha(path) != artifact['sha256']:
                raise ValueError(f'Invalid committed validation predictions: {path}')
        for item in index['criteria'].values():
            committed = history[item['epoch']-1]['validation_predictions']
            if item['predictions_sha256'] != committed['sha256']:
                raise ValueError(f'Selected validation checkpoint differs from committed history: {out}')
    return index


def evaluation_artifacts(out, job, index, plan):
    if plan is None:
        raise ValueError('A frozen evaluation plan is required to verify test artifacts')
    report = verified_report(out, job, 'test-report.json')
    fixture = job['config'].get('smoke_fixture')
    if bool(report.get('fixture')) != bool(fixture):
        raise ValueError(f'Evaluation fixture identity differs: {out}')
    intended = plan['runs'].get(job['run_id'])
    if (not intended or intended != {'key': job['key'], 'index_sha256': file_sha(out/'checkpoint-index.json')}
            or report['evaluation_plan_key'] != evaluation_identity(plan, job)
            or set(report['results']) != set(CHECKPOINTS) or report['primary'] != 'macro-f1'):
        raise ValueError(f'Evaluation differs from frozen plan: {out}')
    if report['schema_version'] == 3:
        roles = report['prediction_roles']
        expected = job['identity']['prediction_ids_sha256']
        primary = 'assessment' if job['config']['partition'] == 'refit' else 'oof'
        if (roles.keys() != expected.keys() or report['primary_role'] != primary
                or report['results'] != roles[primary]['results'] or report['coverage'] != roles[primary]['coverage']):
            raise ValueError('OOF report does not match the declared prediction roles')
        for role, record in roles.items():
            if set(record['results']) != set(CHECKPOINTS):
                raise ValueError('Prediction role is missing frozen selectors')
            verified = {}
            for criterion, result in record['results'].items():
                item = index['criteria'][criterion]
                name = f'{role}-predictions-epoch-{item["epoch"]}.json'
                if (result['predictions'] != name or result['epoch'] != item['epoch']
                        or result['checkpoint_sha256'] != item['weights_sha256']
                        or result['metrics']['support'] != record['coverage']['documents']):
                    raise ValueError('OOF prediction role differs from its stored checkpoint or support')
                if name in verified:
                    if verified[name] != result:
                        raise ValueError('Coincident OOF checkpoint aliases disagree')
                    continue
                rows = verified_prediction(out/name, {'file': name, 'sha256': result['predictions_sha256']},
                                           role=role, key=job['key'], epoch=item['epoch'], weights=item['weights_sha256'])
                if fingerprint([r['doc_id'] for r in rows]) != expected[role]:
                    raise ValueError('OOF prediction membership differs from the frozen role')
                verified[name] = result
        return report
    checked = {}
    for criterion, item in index['criteria'].items():
        result = report['results'][criterion]
        path = (f'test-predictions-epoch-{item["epoch"]}.json' if report.get('schema_version') == 2
                else f'test-predictions-{criterion}.json')
        if (result['epoch'] != item['epoch'] or result['checkpoint_sha256'] != item['weights_sha256']
                or result['predictions'] != path
                or not result['metrics'] or result['metrics']['support'] != report['coverage']['documents']):
            raise ValueError(f'Invalid frozen evaluation result: {out}/{criterion}')
        if path not in checked:
            if report.get('schema_version') == 2:
                predictions = verified_prediction(
                    out / path, {'file': path, 'sha256': result['predictions_sha256']},
                    ids=fixture['evaluation_ids'] if fixture else None,
                    role='fixture-evaluation' if fixture else 'test', key=job['key'],
                    epoch=item['epoch'], weights=item['weights_sha256'])
                if len(predictions) != report['coverage']['documents']:
                    raise ValueError(f'Test prediction document count differs: {out}/{criterion}')
            elif file_sha(out / path) != result['predictions_sha256']:
                raise ValueError(f'Test prediction checksum differs: {out}/{criterion}')
            checked[path] = result
        elif checked[path] != result:
            raise ValueError(f'Coincident checkpoint aliases disagree: {out}/{criterion}')
    return report


# Published references and result comparison.

def references(root):
    paper = read_json(root / 'legacy/paper-results.json')
    history = read_json(root / 'legacy/historical-results.json')
    if len(paper['rows']) != 9 or len(history['rows']) != 4 or (
        paper['score_unit'] != 'percent' or history['score_unit'] != 'percent'
    ):
        raise ValueError('Expected the nine published and four historical percentage references')
    return paper, history


def results_by_run(root, manifest):
    plan_path = root / 'evaluation-plan.json'
    plan = read_json(plan_path) if plan_path.is_file() else None
    tests, histories = [], {}
    for job in manifest['jobs']:
        c = job['config']
        out = root / job['relative_path']
        if (out/'train-report.json').is_file():
            training = verified_report(out, job, 'train-report.json')
            if training.get('fixture') is not False:
                raise ValueError(f'Expected a production report: {out}')
            histories[job['run_id']] = training['history']
        if not (out/'test-report.json').is_file():
            continue
        if plan is None:
            raise ValueError(f'Test report requires a validation freeze: {out}')
        verify_frozen_selection(root, plan, job)
        test = evaluation_artifacts(out, job, training_artifacts(out, job), plan)
        env = read_json(out / 'evaluate-environment.json')
        for track, result in test['results'].items():
            metrics = result['metrics']
            tests.append({
                'protocol': c['dataset_protocol'], 'model': c['model'], 'context': c['context'],
                'configuration': configuration_key(c['model'], c['context']), 'seed': c['seed'],
                'run_id': job['run_id'], 'track': track, 'epoch': result['epoch'],
                'prediction_path': out / result['predictions'], 'prediction_sha256': result['predictions_sha256'],
                'metrics': {**metric_values(metrics),
                            'peak_memory_gib': test['peak_gpu_allocated_bytes'] / 2**30,
                            'parameters_millions': env['params'] / 1e6,
                            'content_coverage': test['coverage']['mean_content_coverage'],
                            'truncation_rate': test['coverage']['truncation_rate']},
                'details': metrics,
            })
    return tests, histories, plan


def grouped_scores(results):
    groups = defaultdict(list)
    for result in results:
        groups[result['protocol'], result['configuration'], result['track']].append(result['metrics'])
    return {key: (len(values), summarize_seeds(values)) for key, values in groups.items()}


def load_predictions(path, *, expected=None):
    """Notebook helper for verified reports and historical list-format fixtures."""
    if expected is not None:
        return verified_prediction(path, {'file': path.name, 'sha256': expected})
    return prediction_rows(path)


def paired_comparisons(results, *, draws=1000, seed=42):
    groups = defaultdict(dict)
    for result in results:
        if result['track'] == PRIMARY_TRACK:
            groups[result['configuration']][result['seed'], result['protocol']] = result
    expected = {(seed, protocol) for seed in SEEDS for protocol in ('original', 'clean')}
    paired = []
    for key, cells in sorted(groups.items()):
        if cells.keys() != expected:
            continue
        reference, differences, pairs = None, [], []
        for fit_seed in SEEDS:
            corresponding = [cells[fit_seed, protocol] for protocol in ('original', 'clean')]
            documents = [load_predictions(r['prediction_path'], expected=r['prediction_sha256'])
                         for r in corresponding]
            for rows in documents:
                observed = [(row['doc_id'], row['true_label_id'], row['group_id'], row['text_sha256']) for row in rows]
                if reference is None:
                    reference = observed
                elif observed != reference:
                    raise ValueError(f'Paired test identity differs: {key}/{fit_seed}')
            pairs.append([[LABELS.index(row['predicted_label']) for row in rows] for rows in documents])
            old, new = (result['metrics'] for result in corresponding)
            differences.append({name: new[name] - old[name] if new[name] is not None and old[name] is not None else None
                                for name in new})
        intervals = paired_intervals(reference, pairs, draws, seed)
        paired.append({'configuration': key, 'seed_differences': differences,
                       'metrics': summarize_seeds(differences), 'intervals': intervals})
    return paired


def paired_intervals(reference, pairs, draws, seed):
    truth = np.array([row[1] for row in reference])
    families, inverse = np.unique([row[2] for row in reference], return_inverse=True)
    if len(families) < 2:
        raise ValueError('A grouped test bootstrap requires at least two families')
    rng = np.random.default_rng(seed)
    multiplicities = rng.multinomial(len(families), np.repeat(1 / len(families), len(families)), size=draws)
    f1_deltas, cost_deltas = [], []
    for old, new in pairs:
        outcomes = []
        for prediction in (old, new):
            by_group = np.zeros((len(families), 4, 4), dtype=int)
            np.add.at(by_group, (inverse, truth, prediction), 1)
            confusion = (multiplicities @ by_group.reshape(len(families), 16)).reshape(draws, 4, 4)
            diag = np.diagonal(confusion, axis1=-2, axis2=-1)
            totals = confusion.sum(axis=-2) + confusion.sum(axis=-1)
            f1 = np.divide(2 * diag, totals, out=np.zeros_like(totals, dtype=float), where=totals != 0).mean(axis=-1)
            cost = (confusion * np.asarray(COST)).sum(axis=(-1, -2)) / confusion.sum(axis=(-1, -2))
            outcomes.append((f1, cost))
        f1_deltas.append(outcomes[1][0] - outcomes[0][0])
        cost_deltas.append(outcomes[1][1] - outcomes[0][1])
    return {'families': len(families), 'draws': draws,
            'macro_f1': np.percentile(np.mean(f1_deltas, axis=0), [2.5, 97.5]).tolist(),
            'mean_realized_cost': np.percentile(np.mean(cost_deltas, axis=0), [2.5, 97.5]).tolist()}
