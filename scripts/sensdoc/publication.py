"""Portable figures and aggregate publication artifacts for the SensDoc walkthrough."""

from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path
import tempfile

from .data import BASELINE, LABELS, MODELS, PROTOCOLS, ROOT, SEEDS, SMOKE, file_sha, fingerprint, read_json, write_json
from .scoring import PRIMARY_TRACK, TRACKS, summarize_seeds

PLOT_ENCODER_COLORS = {
    'bert': '#0072B2',
    'xlmr': '#E69F00',
    'mdeberta': '#009E73',
    'longformer': '#D55E00',
    'mmbert': '#CC79A7',
}
PLOT_CONTEXT_MARKERS = {
    'truncated': 'o', 'doc-structure-chunks': 's', 'semantic-chunks': 'D',
    'llm-chunks': '^', 'full-context': '*',
}
PLOT_CONTEXT_LABELS = {
    'truncated': 'Truncated', 'doc-structure-chunks': 'Document structure',
    'semantic-chunks': 'Semantic chunks', 'llm-chunks': 'LLM chunks',
    'full-context': 'Native full context',
}


def encoder_legend():
    """Return the encoder colours and context shapes for a shared legend."""
    from matplotlib.lines import Line2D

    return [
        *[Line2D([], [], color=colour, lw=2.5, label=MODELS[model][2])
          for model, colour in PLOT_ENCODER_COLORS.items()],
        *[Line2D([], [], color='#475967', marker=marker, linestyle='none',
                 label=PLOT_CONTEXT_LABELS[context])
          for context, marker in PLOT_CONTEXT_MARKERS.items()],
    ]


@lru_cache(maxsize=1)
def encoder_catalogue_stage():
    spec = importlib.util.spec_from_file_location('encoder_catalogue', ROOT/'scripts/2.1-training-encoders.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


def historical_artifact_paths(root):
    """Verify the migration receipt and return one directory per frozen run ID."""
    root = root.resolve()
    stage = encoder_catalogue_stage()
    _, expected = stage.historical_catalogue(root)
    receipt = read_json(root/'manifest-history/canonical-baseline-v1.json')
    if receipt != expected or len({entry['run_id'] for entry in receipt['runs']}) != len(receipt['runs']):
        raise ValueError('Historical migration does not match the frozen controls')
    stage.verified_historical_paths(root, receipt)
    return {entry['run_id']: root/entry['canonical_path'] for entry in receipt['runs']}


def fixed_catalogue_coverage(root, suite):
    """Describe clean extension coverage separately from the historical scores."""
    from .scoring import metric_values, verified_report

    stage = encoder_catalogue_stage()
    planned = {(model, context, f'{aggregation}--{head}--{loss}'): dict.fromkeys(SEEDS, 'pending')
               for group, model, context, aggregation in stage.catalogue(suite) if group != 'A'
               for head, loss, _ in (stage.BUNDLES[aggregation],)}
    by_slot = defaultdict(dict)
    baseline_path = root/'experiment-manifest.json'
    baseline_hash = fingerprint(read_json(baseline_path)) if baseline_path.is_file() else None
    for path in sorted(root.glob('encoder-catalogue-*.json')):
        manifest = read_json(path)
        if (manifest.get('schema_version') != 3 or manifest.get('fixture') is not False
                or manifest.get('experiment_family') != 'fixed-cumulative'):
            continue
        if baseline_hash is None or manifest['historical_manifest_sha256'] != baseline_hash:
            raise ValueError('Fixed catalogue points to a different historical baseline')
        stage.validate_experiment_manifest(manifest)
        _, ledger = stage.ledger_at(root, manifest)
        for job in manifest['jobs']:
            config = job['config']
            if config.get('experiment_family') != 'fixed-extension':
                continue
            key = config['model'], config['context'], config['bundle']
            seed = config['seed']
            if key in planned and seed in planned[key]:
                states = ledger['runs'][job['run_id']]
                by_slot[key, seed].setdefault(job['key'], (job, []))[1].append(states)
    scored = defaultdict(list)
    for (key, seed), jobs in by_slot.items():
        if len(jobs) != 1:
            planned[key][seed] = 'identity-conflict'
            continue
        job, states = next(iter(jobs.values()))
        if stage.completed(root, job, 'evaluate'):
            planned[key][seed] = 'evaluated'
            out = root/job['relative_path']
            result = verified_report(out, job, 'test-report.json')['results'][PRIMARY_TRACK]
            scored[key].append(metric_values(result['metrics']))
        else:
            trained = stage.completed(root, job, 'train')
            phase = 'evaluate' if trained else 'train'
            planned[key][seed] = 'trained' if trained else 'pending'
            phase_states = {entry[phase]['state'] for entry in states}
            for state in ('running', 'interrupted', 'failed'):
                if state in phase_states:
                    planned[key][seed] = f'{phase}-{state}'
                    break
    rows = []
    for (model, context, bundle), states in planned.items():
        results = scored[model, context, bundle]
        rows.append(dict(protocol='clean', model=model, context=context, bundle=bundle,
                         expected_seeds=len(states), evaluated_seeds=len(results),
                         seed_status=states, metrics=summarize_seeds(results) if results else None))
    return dict(suite=suite, extension_expected_runs=len(rows)*len(SEEDS),
                extension_evaluated_runs=sum(row['evaluated_seeds'] for row in rows), configurations=rows)

DIMENSIONS = {
    'language': ('en', 'fr'),
    'generator': ('gpt4', 'gpt4syn', 'vicuna', 'vicuna13syn'),
    'bert_length': ('over-512', 'at-most-512'),
    **{key: ('true', 'false') for key in ('original_cross_test_group', 'test_duplicate_group',
                                          'own_class_family', 'ambiguous_mentions')},
}
CLASS_FIELDS = ('precision', 'recall', 'f1', 'support', 'underclassification_rate')
DETAIL_FIELDS = ('support', 'coverage', 'ordinal_mse', 'adjacent_error_rate', 'multilevel_error_rate',
                 'mean_normalized_realized_cost', 'restricted_recall', 'confidential_recall', 'seconds',
                 'batch_forward_seconds')
GROUP_FIELDS = ('support', 'accuracy', 'qwk', 'ordinal_mae', 'nll', 'brier', 'ece', 'ucr', 'sucr', 'ocr',
                'mean_realized_cost', 'restricted_recall', 'confidential_recall')
METRIC_FIELDS = (*[f'{avg}_{key}' for avg in ('micro', 'macro', 'weighted') for key in ('precision', 'recall', 'f1')],
                 'accuracy', 'qwk', 'ordinal_mae', 'nll', 'brier', 'ece', 'ucr', 'sucr', 'ocr',
                 'high_sensitivity_ucr', 'mean_realized_cost', 'documents_per_second', 'processed_encoder_tokens',
                 'seconds_per_document', 'peak_memory_gib', 'parameters_millions', 'content_coverage',
                 'truncation_rate', 'confidential_precision', 'confidential_recall', 'restricted_precision',
                 'restricted_recall', 'at_least_confidential_precision', 'at_least_confidential_recall')


def save_figure(fig, notebook, name):
    """Export the current notebook figure with GitHub-friendly styling."""
    directory = ROOT / 'notebooks/figures' / notebook
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f'{notebook}-{name}.png', dpi=190, bbox_inches='tight', facecolor='white')


def numeric(row, fields):
    return {key: value if type(value := row.get(key)) in (int, float) and math.isfinite(value) else None
            for key in fields}


def result_summary(manifest, results, histories):
    by_track = defaultdict(dict)
    for result in results:
        key = result['protocol'], result['model'], result['context'], result['track']
        if result['seed'] in by_track[key]:
            raise ValueError(f'Duplicate evaluated seed for {key}')
        by_track[key][result['seed']] = result
    planned = defaultdict(list)
    for job in manifest['jobs']:
        c = job['config']
        planned[c['dataset_protocol'], c['model'], c['context']].append(job)
    exports = {}
    for protocol in PROTOCOLS:
        jobs = [job for (p, _, _), entries in planned.items() if p == protocol for job in entries]
        rows = []
        for (p, model, context), entries in planned.items():
            if p != protocol:
                continue
            for track in TRACKS:
                runs = by_track[p, model, context, track]
                if not set(runs) <= {job['config']['seed'] for job in entries}:
                    raise ValueError('Publication encountered a seed outside the experiment matrix')
                rows.append({'model': model, 'context': context, 'checkpoint_selection': track,
                             'completed_seeds': len(runs), 'seeds': sorted(runs),
                             'status': 'complete' if len(runs) == len(entries) else 'partial' if runs else 'pending',
                             **summarize_result(list(runs.values()))})
        exports[protocol] = {'schema_version': 1, 'protocol': protocol, 'partition': 'test',
                             'planned_runs': len(jobs), 'expected_seeds': list(SEEDS),
                             'completed_training': sum(job['run_id'] in histories for job in jobs),
                             'completed_evaluations': sum(row['completed_seeds'] for row in rows
                                                          if row['checkpoint_selection'] == PRIMARY_TRACK),
                             'rows': rows}
    return exports


def summarize_result(rows):
    if not rows:
        return {'metrics': {}, 'per_class': {}, 'subgroups': {}, 'confusion_matrix': None}
    details = [row['details'] for row in rows]
    metrics = [{**numeric(row['metrics'], METRIC_FIELDS), **numeric(d, DETAIL_FIELDS),
                'selected_epoch': row['epoch']}
               for row, d in zip(rows, details, strict=True)]
    classes = {label: summarize_seeds([numeric(d.get('per_class', {}).get(label, {}), CLASS_FIELDS)
                                      for d in details]) for label in LABELS}
    subgroups = {}
    for dimension, labels in DIMENSIONS.items():
        by_group = [d.get(f'by_{dimension}', {}) for d in details]
        subgroups[dimension] = {}
        for label in labels:
            groups = [entry[label] for entry in by_group if label in entry]
            if groups:
                subgroups[dimension][label] = summarize_seeds([
                    {**numeric(group, GROUP_FIELDS), 'macro_f1': group['macro']['f1']} for group in groups])
    matrices = [d['confusion_matrix'] for d in details]
    if any(len(matrix) != len(LABELS) or any(len(row) != len(LABELS) for row in matrix) for matrix in matrices):
        raise ValueError('Publication requires four-class argmax confusion counts')
    cells = summarize_seeds([{f'{i}/{j}': matrix[i][j] for i in range(len(LABELS)) for j in range(len(LABELS))}
                             for matrix in matrices])
    return {'metrics': summarize_seeds(metrics), 'per_class': classes, 'subgroups': subgroups,
            'confusion_matrix': {'labels': list(LABELS), 'seed_count_statistics': [
                [cells[f'{i}/{j}'] for j in range(len(LABELS))] for i in range(len(LABELS))]}}


def validation_summary(root, plan):
    protocols = {}
    for protocol in PROTOCOLS:
        link = (plan or {}).get('validation_selections', {}).get(protocol)
        if not link:
            protocols[protocol] = {'status': 'pending'}
            continue
        path = root / f'validation-selection-{protocol}.json'
        if link['file'] != path.name or file_sha(path) != link['sha256']:
            raise ValueError(f'Validation selection checksum differs for {protocol}')
        verified = read_json(path)
        if verified['partition'] != 'validation' or verified['protocol'] != protocol:
            raise ValueError(f'Invalid publication selection for {protocol}')
        protocols[protocol] = {'status': 'complete',
                               **{key: verified[key] for key in ('primary_track', 'seed_order', 'selection_rules',
                                                               'pareto_rule', 'aggregate', 'rankings',
                                                               'winners', 'pareto')}}
    return {'schema_version': 1, 'partition': 'validation', 'protocols': protocols}


def compact_smoke(root=SMOKE):
    """Publish a computation summary without machine paths, device IDs or fixture histories."""
    measured = read_json(root/'benchmark-summary.json')
    if measured['missing_configurations']:
        raise ValueError('Publication requires a complete smoke measurement')
    if (root/'_launch-summary.json').is_file():
        suite = read_json(root/'_launch-summary.json')
        manifest = read_json(root/'experiment-manifest.json')
        ledger = read_json(root/'_manifest-status.json')
        if (suite['verified'] is not True or suite['fixture'] is not True or len(manifest['jobs']) != 32
                or suite['manifest_sha256'] != ledger['manifest_sha256']
                or ledger['manifest_sha256'] != fingerprint(manifest)):
            raise ValueError('Publication requires a verified 32-path fixture manifest')
        outcomes = []
        for job in manifest['jobs']:
            c, states = job['config'], ledger['runs'][job['run_id']]
            if any(state['state'] != 'complete' for state in states.values()):
                raise ValueError('Smoke training and evaluation must both complete')
            report = read_json(root/job['relative_path']/'train-report.json')
            outcomes.append({'protocol': c['dataset_protocol'], 'model': c['model'], 'context': c['context'],
                             'state': 'complete', 'elapsed_seconds': states['train']['elapsed_seconds'],
                             'checkpoint_reload': report['reload_seconds'] is not None})
        gpu = states['train']['gpu']['gpu']
        elapsed_seconds = suite['elapsed_seconds']
    else:
        suite = read_json(root/'smoke-verified.json')['suites'][-1]
        if suite['state'] != 'complete':
            raise ValueError('Publication requires a complete smoke measurement')
        outcomes = [{'protocol': run['config']['dataset_protocol'], 'model': run['config']['model'],
                     'context': run['config']['context'], 'state': run['state'],
                     'elapsed_seconds': run['elapsed_seconds'],
                     'checkpoint_reload': 'checkpoint_index' in run['evidence']}
                    for _, run in sorted(suite['outcomes'].items())]
        gpu = next(iter(suite['gpus'].values()))['gpu']
        elapsed = datetime.fromisoformat(suite['end_utc']) - datetime.fromisoformat(suite['start_utc'])
        elapsed_seconds = elapsed.total_seconds()
    return ({'schema_version': 1, 'paths_verified': len(outcomes),
             'physical_devices': len(suite['used_gpu_uuids']), 'gpu': gpu,
             'peak_workers': suite['peak_workers'], 'elapsed_seconds': elapsed_seconds,
             'checkpoint_reloads': sum(row['checkpoint_reload'] for row in outcomes), 'outcomes': outcomes},
            {'schema_version': 1, 'configurations_measured': len(measured['timings']),
             'minimum_steady_updates': measured['minimum_steady_updates'], 'scenarios': measured['scenarios'],
             'timings': {key: numeric(row, ('train_docs_per_sec', 'slow_train_docs_per_sec', 'eval_docs_per_sec',
                                           'slow_eval_docs_per_sec', 'startup_seconds', 'reload_seconds'))
                         for key, row in measured['timings'].items()}})


def export_summaries(root, manifest, results, histories, plan):
    tests = result_summary(manifest, results, histories)
    validation = validation_summary(root, plan)
    destination = root.parent / 'publication' if root.resolve() == BASELINE else root / 'publication'
    for protocol, summary in tests.items():
        write_json(destination / f'{protocol}-results.json', summary, compact=True)
    write_json(destination / 'model-selection.json', validation, compact=True)
    return tests, validation


def update_readme(path, tests):
    start, end = '<!-- BEGIN: BASELINE RESULTS -->', '<!-- END: BASELINE RESULTS -->'
    original = path.read_text(encoding='utf-8')
    if original.count(start) != 1 or original.count(end) != 1 or original.index(start) >= original.index(end):
        raise ValueError('Expected exactly one ordered pair of README result markers')

    def metric(row, field, percent=False):
        stats = row['metrics'].get(field, {})
        value, sd = stats.get('mean'), stats.get('sample_sd')
        if value is None:
            return '—'
        factor, unit = (100, '%') if percent else (1, '')
        spread = f' ± {sd*factor:.2f}' if sd is not None else ''
        return f'{value*factor:.2f}{spread}{unit}'

    lines = ['', '']
    trained = sum(summary['completed_training'] for summary in tests.values())
    evaluated = sum(summary['completed_evaluations'] for summary in tests.values())
    planned = sum(summary['planned_runs'] for summary in tests.values())
    status = (f'All {planned} production runs are pending.' if not trained and not evaluated else
              f'{trained}/{planned} runs trained, {evaluated}/{planned} evaluated.')
    lines.extend([f'**Production status.** {status}',
                  '', 'Tables use the validation macro-F1 checkpoint for each seed. '
                  'Scores are means with sample standard deviations across available seeds.', ''])
    for protocol, summary in tests.items():
        lines.extend([f'#### {protocol.title()} protocol', '',
                      '| Encoder | Context | Seeds | Macro F1 | QWK | Severe underclassification |',
                      '| --- | --- | ---: | ---: | ---: | ---: |'])
        for row in summary['rows']:
            if row['checkpoint_selection'] == PRIMARY_TRACK:
                lines.append(f"| {MODELS[row['model']][2]} | `{row['context']}` | "
                             f"{row['completed_seeds']}/{len(SEEDS)} | {metric(row, 'macro_f1', True)} | "
                             f"{metric(row, 'qwk')} | {metric(row, 'sucr', True)} |")
        lines.extend(['', f"[Aggregate {protocol} results](outputs/publication/{protocol}-results.json)", ''])
        if summary['completed_evaluations']:
            add_result_figure(lines, f'{protocol}-results', f'{protocol.title()} protocol performance grid')
    if evaluated:
        for name, description in (('learning-curves', 'Validation-nominated learning curves'),
                                  ('confusion-and-calibration', 'Confusion and calibration'),
                                  ('paired-protocol-differences', 'Paired original and clean differences')):
            add_result_figure(lines, name, description)
    if trained:
        add_result_figure(lines, 'pareto-frontier', 'Validation macro-F1 and cost Pareto frontiers')
    updated = original[:original.index(start) + len(start)] + '\n'.join(lines) + '\n' + original[original.index(end):]
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(updated)
            stream.close()
            temporary.chmod(path.stat().st_mode & 0o777)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def add_result_figure(lines, name, caption):
    stem = '2.0-baseline-analysis'
    file = Path('notebooks/figures') / stem / f'{stem}-{name}.png'
    if (ROOT / file).is_file():
        lines.extend([f'![{caption}]({file.as_posix()})', ''])
