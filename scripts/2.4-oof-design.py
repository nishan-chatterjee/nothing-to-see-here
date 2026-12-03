#!/usr/bin/env python
"""Plan group-aware development splits and estimate the cost of the SensDoc OOF pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from sensdoc.data import DATA, LABELS, ROOT, SEEDS, file_sha, fingerprint, read_json, write_json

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', choices=(3, 5), type=int, required=True)
    parser.add_argument('--reserve-assessment', action='store_true',
                        help='Reserve one fifth of clean development before cross-fitting')
    parser.add_argument('--gpus', type=int, choices=(1, 2, 4), default=2, help='For wall-time estimates only')
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    args = parser.parse_args()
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
