#!/usr/bin/env python
"""Plan group-aware development splits and estimate the cost of the SensDoc OOF pilot."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from sensdoc.data import DATA, LABELS, ROOT, SEEDS, SMOKE, file_sha, fingerprint, read_json, write_json

SPLIT_FILE = DATA/'clean/split-manifest.json'
ANALYSIS = ROOT/'outputs/baseline-analysis/baseline-inventory.json'
POLICIES = ROOT/'outputs/decision-analysis/frozen-policies.json'
OUTPUT = ROOT/'outputs/oof-design'
GIB = 2**30
SEED = 2403


# Reserve assessment families before assigning cross-fitting folds.

def partitions(source, n_splits, seed, reserved):
    groups = {doc_id: row['group_id'] for doc_id, row in source['documents'].items()}
    test = set(source['partition_ids']['test'])
    all_dev = sorted(source['partition_ids']['train'] + source['partition_ids']['validation'])
    if len(set(all_dev)) != 3161 or set(all_dev) & test or {groups[i] for i in all_dev} & {groups[i] for i in test}:
        raise ValueError('Frozen clean development membership differs or touches test')

    def group_split(ids, k, random_state):
        labels = [source['documents'][doc_id]['label'] for doc_id in ids]
        family = [groups[doc_id] for doc_id in ids]
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        for train, held in splitter.split(np.zeros(len(ids)), labels, family):
            yield [ids[i] for i in train], [ids[i] for i in held]

    dev, assessment = next(group_split(all_dev, 5, seed)) if reserved else (all_dev, [])
    folds = []
    for outer, (outer_train, prediction) in enumerate(group_split(dev, n_splits, seed+1), 1):
        fit, checkpoint = next(group_split(outer_train, 10, seed+1+outer))
        roles = dict(fit=fit, checkpoint_validation=checkpoint, oof_prediction=prediction)
        grouped = {role: {groups[i] for i in ids} for role, ids in roles.items()}
        if (len(set.union(*grouped.values())) != sum(map(len, grouped.values()))
                or any({source['documents'][i]['label'] for i in ids} != set(LABELS) for ids in roles.values())
                or set(fit+checkpoint+prediction) != set(dev)):
            raise ValueError('A cross-fitting fold has overlapping groups, missing classes or missing documents')
        folds.append(dict(fold=outer, roles=roles))
    predicted = Counter(i for fold in folds for i in fold['roles']['oof_prediction'])
    if predicted != Counter(dev) or {groups[i] for i in assessment} & {groups[i] for i in dev}:
        raise ValueError('OOF coverage or independent assessment separation failed')
    assessment_refit = {}
    if assessment:
        refit, validation = next(group_split(dev, 10, seed+100))
        if {groups[i] for i in refit} & {groups[i] for i in validation} or set(refit+validation) != set(dev):
            raise ValueError('Assessment refit touches checkpoint-validation families')
        assessment_refit = dict(fit=refit, checkpoint_validation=validation, assessment_prediction=assessment)
    return folds, assessment_refit, assessment


def audit(rows, ids):
    documents = [rows[doc_id] for doc_id in ids]
    return dict(documents=len(ids), families=len({row['group_id'] for row in documents}),
                **{field: dict(sorted(Counter(row[field] for row in documents).items()))
                   for field in ('label', 'language', 'model')})


def freeze_encoder_design(source, output):
    """Freeze the previously audited 3-fold membership without using policy scores."""
    folds, refit, assessment = partitions(source, 3, SEED, True)
    if len(assessment) != 633 or sum(len(f['roles']['oof_prediction']) for f in folds) != 2528:
        raise ValueError('The approved exact OOF and assessment membership must be preserved')
    design = {f'fold-{i}': {
        'fit': f['roles']['fit'], 'checkpoint_validation': f['roles']['checkpoint_validation'],
        'oof': f['roles']['oof_prediction'],
    } for i, f in enumerate(folds)}
    design['refit'] = dict(fit=refit['fit'], checkpoint_validation=refit['checkpoint_validation'],
                           assessment=assessment, **{'test-transfer': source['partition_ids']['test']})
    artifact = dict(schema_version=2, seed=SEEDS[0], split_seed=SEED, historical_split_sha256=file_sha(SPLIT_FILE),
                    roles=design, audit={part: {name: audit(source['documents'], ids) for name, ids in roles.items()}
                                         for part, roles in design.items()})
    if output.is_file() and read_json(output) != artifact:
        raise ValueError('Existing encoder split design has different frozen membership')
    if not output.is_file():
        write_json(output, artifact, compact=True)
    print(json.dumps(artifact['audit'], indent=2))


# A40 planning estimates from the three completed clean seeds.

def estimate(inventory, pool, work, devices):
    times, snapshots = [], []
    for roles in work:
        for name in pool:
            configs = [row for row in inventory['rows'] if row['configuration'] == name and row['protocol'] == 'clean']
            if {r['seed'] for r in configs} != set(SEEDS):
                raise ValueError('Incomplete reference coverage for OOF cost estimation')
            seconds = []
            for row in configs:
                e = row['efficiency']
                variable_fit = e['fitting_seconds']*len(roles['fit'])/2845
                variable_val = e['validation_seconds']*len(roles['checkpoint_validation'])/316
                io_and_other = e['train_gpu_hours']*3600-e['fitting_seconds']-e['validation_seconds']
                seconds.append(variable_fit+variable_val+io_and_other)
            times.append(median(seconds)/3600)
            snapshots.append(max(row['weights_bytes']/row['retained_weights']/GIB for row in configs))
    load = [0.] * devices
    for hours in sorted(times, reverse=True):
        load[load.index(min(load))] += hours
    # Keep one selected weight snapshot per fit. Up to ten improved epochs and
    # two concurrent atomic copies of AdamW-resume state can coexist per worker.
    extra = 15*sum(sorted(snapshots, reverse=True)[:devices])
    return dict(fits=len(times), a40_gpu_hours=sum(times),
                wall_hours_greedy=max(load), devices=devices, one_snapshot_per_fit_gib=sum(snapshots),
                temporary_peak_gib=sum(snapshots)+extra, prediction_storage_allowance_gib=.5)


def h100_projection(design_path, output, devices):
    """Scale bounded H100 fitting samples, with explicit proxies for unmeasured paths."""
    spec = importlib.util.spec_from_file_location('trainer', ROOT/'scripts/2.1-training-encoders.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    measured = []
    for path in sorted(SMOKE.glob('runs/*/encoder-catalogue-*.json')):
        manifest = read_json(path)
        if manifest['experiment_family'] != 'fixed-fixture':
            continue
        summary = stage.control_directory(path.parent, manifest)/'_launch-summary.json'
        if not summary.is_file() or not read_json(summary)['verified']:
            continue
        for job in manifest['jobs']:
            directory = path.parent/job['relative_path']
            worker = read_json(directory/'train-environment.json')
            hardware = read_json(directory/'run-config.json')['environment']['gpu']
            if 'H100' not in hardware:
                continue
            training = read_json(directory/'train-report.json')
            epoch = training['history'][-1]
            if epoch['documents'] < 33:
                continue  # Tiny resume checks are too small to anchor throughput estimates.
            samples = [epoch['train_seconds']/epoch['documents']]
            if epoch['steady_seconds'] and epoch['steady_documents']:
                samples.append(epoch['steady_seconds']/epoch['steady_documents'])
            val = epoch['validation']
            weights = max(v['size_bytes'] for v in read_json(directory/'checkpoint-index.json')['criteria'].values())
            config = job['config']
            measured.append(dict(model=config['model'], context=config['context'], aggregation=config['aggregation'],
                documents=epoch['documents'], hardware=hardware, train_seconds=epoch['train_seconds'],
                steady_documents=epoch['steady_documents'], steady_seconds=epoch['steady_seconds'],
                fitting_seconds_per_document=median(samples), slower_fixture_seconds_per_document=max(samples),
                eval_seconds_per_document=val['seconds']/val['support'], startup=worker['startup_seconds'],
                checkpoint_seconds=epoch['selection_save_seconds']+epoch['last_save_seconds'],
                weight_gib=weights/GIB, resume_gib=training['checkpoint_storage']['resume_bytes']/GIB,
                validation_json_bytes=epoch['validation_predictions']['bytes']/val['support'],
                peak_gib=training['peak_gpu_allocated_bytes']/GIB))
    if not measured:
        raise ValueError('H100 projections require completed and verified fixture measurements')
    design = read_json(design_path)['roles']
    historical = read_json(ANALYSIS)['rows']
    ratios = {(model, context): median(row['efficiency']['fitting_seconds']/(2845*row['efficiency']['epochs'])
                                      for row in historical if row['protocol'] == 'clean'
                                      and row['model'] == model and row['context'] == context)
              for model, contexts in stage.CONTEXTS.items() for context in contexts}

    def relative_workload(model, context):
        alt = 'semantic-chunks' if 'semantic-chunks' in stage.CONTEXTS[model] else 'full-context'
        return ratios[model, context] if (model, context) in ratios else ratios[model, alt]

    def projected(model, context, agg, counts):
        exact = [r for r in measured if (r['model'], r['context'], r['aggregation']) == (model, context, agg)]
        if exact:
            proxy, factor, spread = exact, 1., 1.3
        else:
            proxy = [r for r in measured if r['model'] == model and r['context'] == context]
            proxy = proxy or [r for r in measured if r['model'] == model and ('chunks' in r['context']) == ('chunks' in context)]
            proxy = proxy or [r for r in measured if r['aggregation'] == agg]
            proxy = proxy or [r for r in measured if ('chunks' in r['context']) == ('chunks' in context)]
            proxy = proxy or measured
            factor = relative_workload(model, context)/median(relative_workload(r['model'], r['context']) for r in proxy)
            # Within-A40 workload ratios serve only as relative proxies. The reference throughput
            # and checkpoint timing are from this H100. The scenario width covers transfer uncertainty.
            spread = 1.7
        nfit, nval, npredict = counts
        fits = median(r['fitting_seconds_per_document'] for r in proxy)
        slower = max(r['slower_fixture_seconds_per_document'] for r in proxy)
        val = median(r['eval_seconds_per_document'] for r in proxy)*factor
        saves = median(r['checkpoint_seconds'] for r in proxy)
        boot = median(r['startup'] for r in proxy)
        central = 2*boot+10*(fits*nfit*factor+val*(nval+128)+saves)+3*npredict*val
        slow = 2.5*boot+10*(slower*nfit*factor*spread+1.5*val*(nval+128)+1.5*saves)+4*npredict*val
        known = [r['weight_gib'] for r in measured if r['model'] == model]
        weight = max(known) if known else max(row['weights_bytes']/row['retained_weights']/GIB
                                             for row in historical if row['model'] == model)
        bytes_per_prediction = max(r['validation_json_bytes'] for r in proxy)
        return dict(central=central/3600, stress=slow/3600, weights=weight, measured_match=bool(exact),
                    prediction_gib=(10*nval+3*npredict)*bytes_per_prediction/GIB)

    def summarize(tasks, previous_gib=0):
        storage = sum(3*r['weights']+r['prediction_gib'] for r in tasks)
        pending = 3*sum(sorted((r['weights'] for r in tasks),reverse=True)[:devices])
        barrier = 3*sum(r['weights'] for r in tasks)
        hours = {}
        for scenario in ('central','stress'):
            total = sum(r[scenario] for r in tasks)
            loads = [0.]*devices
            for h in sorted((r[scenario] for r in tasks),reverse=True):
                loads[loads.index(min(loads))] += h
            hours[scenario] = dict(gpu_hours=total, ideal_device_hours=max(loads))
        return dict(fits=len(tasks), exact_measurement_fits=sum(r['measured_match'] for r in tasks),
                    retained_upper_gib=storage, peak_barrier_with_margin_gib=1.1*(previous_gib+storage+barrier+pending),
                    **hours)

    blocks = {}
    for suite in ('baseline','semantic','core','full'):
        values = list(stage.catalogue(suite))
        fixed_tasks = [projected(*row[1:],(2845,316,816)) for row in values if row[0] != 'A' for _ in SEEDS]
        oof_tasks = [projected(*row[1:],(len(roles['fit']),len(roles['checkpoint_validation']),
                                        sum(len(ids) for name,ids in roles.items() if name in ('oof','assessment','test-transfer'))))
                     for row in values for roles in design.values()]
        fixed = summarize(fixed_tasks)
        oof = summarize(oof_tasks,fixed['retained_upper_gib'])
        blocks[suite] = dict(fixed=fixed,oof=oof,
            combined_central_gpu_hours=fixed['central']['gpu_hours']+oof['central']['gpu_hours'],
            combined_stress_gpu_hours=fixed['stress']['gpu_hours']+oof['stress']['gpu_hours'])
    result = dict(hardware='NVIDIA H100 NVL', devices=devices, measurements=measured, suites=blocks,
                  scope='Fixture-scaled ten-epoch scenarios. Startup and I/O from independent fixtures. Ideal '
                        'schedules exclude contention, preemption, final plotting and optional deployment benchmarks.')
    write_json(output, result, compact=True)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', choices=(3, 5), type=int)
    parser.add_argument('--freeze-encoder-design', type=Path,
                        help='Freeze the approved three-fold encoder roles at this path')
    parser.add_argument('--estimate-h100', type=Path, help='Estimate runtime using the given frozen encoder design')
    parser.add_argument('--reserve-assessment', action='store_true',
                        help='Reserve one fifth of clean development before cross-fitting')
    parser.add_argument('--gpus', type=int, choices=(1, 2, 4), default=2, help='For wall-time estimates only')
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.estimate_h100:
        h100_projection(args.estimate_h100, args.output_root/'h100-projection.json', args.gpus)
        return
    if args.freeze_encoder_design:
        freeze_encoder_design(read_json(SPLIT_FILE), args.freeze_encoder_design)
        return
    if args.folds is None:
        parser.error('Choose --folds or --freeze-encoder-design')
    source, inventory, policy = map(read_json, (SPLIT_FILE, ANALYSIS, POLICIES))
    if policy['experiment_sha'] != inventory['manifest_sha256']:
        raise ValueError('Cost reference and frozen shortlist are from different experiments')
    folds, assessment_refit, assessment = partitions(source, args.folds, SEED, args.reserve_assessment)
    roles = [fold['roles'] for fold in folds]
    summary = dict(folds=args.folds, split_seed=SEED, model_seed=SEEDS[0], shortlist=policy['pool'],
                   independent_assessment=bool(assessment),
                   assessment=audit(source['documents'], assessment), fold_roles=[
                       {role: audit(source['documents'], ids) for role, ids in fold.items()} for fold in roles],
                   cross_fit=estimate(inventory, policy['pool'], roles, args.gpus))
    if assessment_refit:
        summary['assessment_refit'] = {role: audit(source['documents'], ids) for role, ids in assessment_refit.items()}
        summary['total_including_assessment_refit'] = estimate(
            inventory, policy['pool'], [*roles, assessment_refit], args.gpus)
    design = dict(schema_version=1, split_sha=file_sha(SPLIT_FILE), policy_sha=fingerprint(policy), summary=summary,
                  folds=folds, assessment_refit=assessment_refit)
    scenario = f'{args.folds}-fold-{"assessment" if assessment else "all-development"}'
    write_json(args.output_root/f'{scenario}.json', design, compact=True)
    print(json.dumps({key: value for key, value in summary.items() if key != 'fold_roles'}, indent=2))


if __name__ == '__main__':
    main()
