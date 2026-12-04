#!/usr/bin/env python
"""Train or evaluate one SensDoc encoder or verify its experiment artifacts."""

# 1. Imports and shared configuration

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import csv
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

from sensdoc.data import (
    BASELINE, CONTEXTS, DATA, DEFAULT_MANIFEST, LABELS, MODELS, PROTOCOLS, ROOT, SEEDS, SMOKE, STRATEGIES,
    checkpoint_identity, context_cap, file_sha, fingerprint, identity, load_tokenizer, model_input_path,
    model_path, read_json, tokenizer_files, write_json,
)
from sensdoc.scoring import (
    CHECKPOINTS, COST, RETENTION_POLICY, evaluation_artifacts, evaluation_identity, freeze_selection,
    job_for, snapshot_name, training_artifacts, validate_manifest, verified_prediction,
    verify_frozen_selection,
)

GIB = 2**30
BENCHMARK = SMOKE / 'benchmark-summary.json'
ENTRY_POINT = ROOT / 'scripts/2.1-training-encoders.py'
LAST_STATE = 'last-model.pt'
RETENTION = 'checkpoint-retention.json'
CODE = ('scripts/2.1-training-encoders.py', 'scripts/sensdoc/data.py', 'scripts/sensdoc/scoring.py',
        'slurm/2.1-training-encoders.sh')
BUNDLES = {
    'mean-logits': ('categorical-linear', 'ce', {}),
    'smooth-evidence': ('categorical-linear', 'ce', {'beta': 4.0}),
    'attention': ('categorical-linear', 'ce', {}),
    'ordinal-mean': ('ordinal-monotone', 'ordinal-bce', {'probability_floor': 1e-8}),
    'ordinal-max': ('ordinal-monotone', 'ordinal-bce', {'probability_floor': 1e-8}),
    'hierarchical-attention': ('categorical-linear', 'ce',
                              {'width': 128, 'heads': 4, 'layers': 1, 'dropout': .1}),
}
BASE_BUNDLE = 'mean-logits--categorical-linear--ce'
GROUPS = {'baseline': 'A', 'semantic': 'ABCD', 'core': 'ABCD', 'full': 'ABCDE'}
CHUNK_COMPATIBILITY = ROOT/'outputs/encoder-chunk-compatibility'


def load_training_dependencies():
    # Status helpers run throughout the queue and need only the standard library.
    global np, torch, F, DataLoader, transformers, get_linear_schedule_with_warmup
    global prediction_rows, save_predictions, scores, FAMILIES

    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    import transformers
    from transformers import get_linear_schedule_with_warmup
    from sensdoc.scoring import WORD_FAMILIES, prediction_rows, save_predictions, scores

    FAMILIES = {key: re.compile(value, re.I) for key, value in WORD_FAMILIES.items()}

LOG = logging.getLogger(__name__)
LABEL_MAP = {label: i for i, label in enumerate(LABELS)}
SELECTION = {'macro-f1': ('maximize', lambda val: val['macro']['f1']),
             'loss': ('minimize', lambda val: val['nll']),
             'cost': ('minimize', lambda val: val['mean_realized_cost'])}

def timestamp():
    return datetime.now(timezone.utc).isoformat()

# 2. Experiment configuration and input provenance

def config_for(model, context, protocol, seed, *, aggregation='mean-logits', family=None):
    extension = context in STRATEGIES and (context not in CONTEXTS[model] or aggregation != 'mean-logits')
    if (context not in CONTEXTS[model] and context not in STRATEGIES
            or aggregation not in BUNDLES or context not in STRATEGIES and aggregation != 'mean-logits'
            or extension and protocol != 'clean'):
        raise ValueError(f'Unsupported encoder, context, aggregation and protocol: {model}/{context}/{aggregation}/{protocol}')
    head, loss, params = BUNDLES[aggregation]
    if model == 'mmbert' and context == 'full-context':
        batch, checkpointing = 1, True
    elif (model == 'longformer' and context == 'full-context'
          or model in ('longformer', 'mmbert') and context in STRATEGIES
          or model == 'mdeberta' and context in ('doc-structure-chunks', 'llm-chunks')):
        batch, checkpointing = 2, True
    elif context in STRATEGIES:
        batch, checkpointing = 4, False
    else:
        batch, checkpointing = 8, False
    config = dict(model=model, context=context, dataset_protocol=protocol, seed=seed, loss=loss,
                max_length=512 if context in STRATEGIES else context_cap(model, context),
                epochs=10, patience=3, min_delta=0.001,
                batch_size=batch, gradient_accumulation_steps=8//batch,
                gradient_checkpointing=checkpointing, learning_rate=2e-5, weight_decay=.01,
                clip_grad_norm=1., warmup_fraction=.10, validation_fraction=.10, precision='bf16',
                train_eval_size=128, label_order=list(LABELS), cost_matrix=COST, cost_rule='argmax',
                aggregation=aggregation, head_type=head, truncation_side='right',
                checkpoint_tie_policy='earliest-strict-improvement')
    if extension or family:
        config.update(experiment_family=family or 'fixed-extension', aggregation_parameters=params.copy(),
                      bundle=f'{aggregation}--{head}--{loss}')
    return config


def catalogue(suite):
    """Canonical clean configuration catalogue in deterministic comparison order."""
    for model, contexts in CONTEXTS.items():
        for context in contexts:
            yield 'A', model, context, 'mean-logits'
    for group in GROUPS[suite][1:]:
        for context in (('semantic-chunks',) if suite == 'semantic' else
                        ('semantic-chunks', 'doc-structure-chunks', 'llm-chunks')):
            for model in MODELS:
                options = {'B': ('mean-logits',) if context not in CONTEXTS[model] else (),
                           'C': ('smooth-evidence', 'attention'), 'D': ('ordinal-mean', 'ordinal-max'),
                           'E': ('hierarchical-attention',)}[group]
                for aggregation in options:
                    yield group, model, context, aggregation


def historical_catalogue(root):
    """Resolve canonical names against the immutable historical experiment."""
    manifest_path = root/'experiment-manifest.json'
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    controls = ('experiment-manifest.json', '_manifest-status.json', 'evaluation-plan.json',
                'validation-selection-original.json', 'validation-selection-clean.json', '_launch-summary.json')
    links = []
    for job in manifest['jobs']:
        relative = Path(job['relative_path'])
        canonical = relative.parent/BASE_BUNDLE/relative.name
        links.append(dict(run_id=job['run_id'], historical_key=job['key'], provenance_path=relative.as_posix(),
                          canonical_path=canonical.as_posix(), bundle=BASE_BUNDLE,
                          effective_aggregation='single-sequence' if job['config']['context'] not in STRATEGIES
                          else 'mean-logits'))
    return manifest, dict(schema_version=1, controls={name: file_sha(root/name) for name in controls}, runs=links)


def verified_historical_paths(root, mapping):
    for entry in mapping['runs']:
        legacy = root/entry['provenance_path']
        canonical = root/entry['canonical_path']
        expected_link = Path('..')/legacy.name
        if (legacy.is_symlink() or legacy.resolve() != legacy or canonical.parent.is_symlink()
                or not canonical.is_symlink() or Path(os.readlink(canonical)) != expected_link
                or canonical.resolve(strict=True) != legacy or not legacy.is_dir()):
            raise ValueError(f'Invalid historical canonical alias for {entry["run_id"]}')


def migrate_historical(root, *, check_only):
    """Publish validated alias entries without modifying any historical payload."""
    root = root.resolve(strict=True)
    history = root/'manifest-history'
    receipt = history/'canonical-baseline-v1.json'
    with (root/'_launcher.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, mapping = historical_catalogue(root)
        plan = read_json(root/'evaluation-plan.json')
        _, state = ledger_at(root, manifest)
        if any(state['runs'][job['run_id']][phase]['state'] != 'complete'
               for job in manifest['jobs'] for phase in job['expected_stages']):
            raise ValueError('Historical migration requires a complete production ledger')
        existing = receipt.is_file()
        if existing and read_json(receipt) != mapping:
            raise ValueError('Historical migration identifiers or controls changed')
        if check_only and not existing:
            raise ValueError('Canonical baseline migration has not been applied')
        for job in manifest['jobs']:
            verify_frozen_selection(root, plan, job)
            if not all(completed(root, job, phase, plan) for phase in job['expected_stages']):
                raise ValueError(f'Historical artifact is incomplete: {job["run_id"]}')
        if not existing:
            history.mkdir(exist_ok=True)
            archive = history/f'baseline-v2-{fingerprint(manifest)[:16]}'
            archive.mkdir(exist_ok=True)
            for name, checksum in mapping['controls'].items():
                destination = archive/name
                if destination.is_symlink():
                    raise ValueError(f'Unsafe archive path: {name}')
                if not destination.exists():
                    temp = archive/f'.{name}.tmp'
                    if temp.exists() or temp.is_symlink():
                        raise ValueError(f'Incomplete archive copy: {temp}')
                    shutil.copyfile(root/name, temp)
                    os.replace(temp, destination)
                if file_sha(destination) != checksum:
                    raise ValueError(f'Historical archive checksum differs for {name}')
            # Preflight the complete mapping before adding aliases.
            for entry in mapping['runs']:
                legacy, canonical = (root/entry[key] for key in ('provenance_path', 'canonical_path'))
                if (legacy.resolve() != legacy or not legacy.is_dir() or canonical.parent.is_symlink()
                        or canonical.parent.resolve() != canonical.parent
                        or os.path.lexists(canonical) and (not canonical.is_symlink()
                            or Path(os.readlink(canonical)) != Path('..')/legacy.name)):
                    raise ValueError(f'Canonical path collision for {entry["run_id"]}')
            for entry in mapping['runs']:
                canonical = root/entry['canonical_path']
                canonical.parent.mkdir(exist_ok=True)
                if not canonical.is_symlink():
                    canonical.symlink_to(Path('..')/Path(entry['provenance_path']).name, target_is_directory=True)
            verified_historical_paths(root, mapping)
            write_json(receipt, mapping, compact=True)
        else:
            verified_historical_paths(root, mapping)
            archive = history/f'baseline-v2-{fingerprint(manifest)[:16]}'
            if archive.is_symlink() or any((archive/name).is_symlink() or file_sha(archive/name) != checksum
                                           for name, checksum in mapping['controls'].items()):
                raise ValueError('Historical migration archive differs from the original controls')
        print(f'{len(mapping["runs"])} historical runs resolve under {BASE_BUNDLE}, with original provenance.')

@lru_cache(maxsize=None)
def digest(path):
    return file_sha(path)


def compatibility_paths(model, context, source):
    base = CHUNK_COMPATIBILITY/model/context
    return base/f'{source}.json', base/f'{source}-metadata.json'


def build_chunk_compatibility():
    """Audit long encoders, adding model-specific offsets only where needed."""
    for name in ('longformer', 'mmbert'):
        tokenizer = load_tokenizer(name)
        files = tokenizer_files(model_path(name))
        for context in STRATEGIES:
            for source in ('train', 'test'):
                data = model_input_path('clean', context, source)
                chunk_path, meta_path = compatibility_paths(name, context, source)
                signature = dict(schema_version=1, source_sha256=file_sha(data), tokenizer=files, cap=512,
                                 boundary_policy='keep-fitting-original-spans-or-bisect-at-safe-space')
                if meta_path.is_file():
                    recorded = read_json(meta_path)
                    if all(recorded[k] == v for k, v in signature.items()) and file_sha(chunk_path) == recorded['sha256']:
                        print(f'{name} {context} {source}: verified {recorded["split_chunks"]} subdivided chunks.')
                        continue
                    raise ValueError(f'Compatibility evidence differs: {meta_path}')
                documents = read_json(data)
                spans, total, subdivisions, largest = {}, 0, 0, 0
                for start in range(0, len(documents), 128):
                    rows = documents[start:start+128]
                    chunks = [c['text'] for row in rows for c in row['chunks']]
                    ids = iter(tokenizer(chunks, truncation=False, verbose=False).input_ids)
                    for row in rows:
                        text = row['text']
                        doc_id = identity(source, row['filename'], text)['doc_id']
                        entries = []
                        for chunk in row['chunks']:
                            a, b = chunk['start'], chunk['end']
                            length = len(next(ids))
                            total += 1
                            largest = max(largest, length)
                            if length <= 512:
                                entries.append([a, b, length])
                                continue
                            subdivisions += 1
                            while a < b:
                                length = len(tokenizer(text[a:b], verbose=False).input_ids)
                                if length <= 512:
                                    entries.append([a, b, length])
                                    break
                                left, right, best = a+1, b-1, a
                                while left <= right:
                                    middle = (left+right)//2
                                    if len(tokenizer(text[a:middle], verbose=False).input_ids) <= 512:
                                        best, left = middle, middle+1
                                    else:
                                        right = middle-1
                                if best == a:
                                    raise ValueError('No valid long-encoder subdivision')
                                whitespace = text.rfind(' ', a, best)
                                end = whitespace+1 if whitespace > a+.8*(best-a) else best
                                length = len(tokenizer(text[a:end], verbose=False).input_ids)
                                if length > 512:
                                    end = best
                                    length = len(tokenizer(text[a:end], verbose=False).input_ids)
                                entries.append([a, end, length])
                                a = end
                        spans[doc_id] = entries
                write_json(chunk_path, spans, compact=True)
                write_json(meta_path, {**signature, 'sha256': file_sha(chunk_path),
                                       'documents': len(spans), 'original_chunks': total,
                                       'largest_original_chunk': largest, 'split_chunks': subdivisions}, compact=True)
                print(f'{name} {context} {source}: {subdivisions}/{total} chunks subdivided (max {largest}).', flush=True)


def input_identity(config, *, include_test=True, data=DATA, resolved_model=None):
    directory = data / config['dataset_protocol']
    context = config['context']
    identity = {'split_sha256': digest(directory / 'split-manifest.json')}
    if context in STRATEGIES:
        chunk = read_json(directory/'chunking-manifest.json')['strategies'][context]
        expected_tokenizer = chunk['config']['tokenizers'].get(config['model'])
        if expected_tokenizer and tokenizer_files(model_path(config['model'])) != expected_tokenizer:
            raise ValueError('Chunk budget tokenizer differs from the current local model')
        identity['chunk_config_sha256'] = chunk['config_sha256']
        if 'fallback_repair_sha256' in chunk:
            identity['fallback_repair_sha256'] = chunk['fallback_repair_sha256']
    for split in ('train', 'test') if include_test else ('train',):
        path = model_input_path(config['dataset_protocol'], context, split, data)
        if context in STRATEGIES:
            identity[f'{split}_sha256'] = chunk['splits'][split]['sha256']
            if digest(path) != identity[f'{split}_sha256']:
                raise ValueError(f'Chunk output SHA-256 differs from manifest: {path}')
            if expected_tokenizer is None:
                spans, metadata = compatibility_paths(config['model'], context, split)
                receipt = read_json(metadata)
                if (receipt['source_sha256'] != identity[f'{split}_sha256']
                        or receipt['tokenizer'] != tokenizer_files(model_path(config['model']))
                        or receipt['cap'] != 512 or receipt['sha256'] != digest(spans)):
                    raise ValueError('Long-encoder chunk compatibility evidence differs')
                identity[f'{split}_chunk_compatibility_sha256'] = digest(metadata)
        else:
            identity[f'{split}_sha256'] = digest(path)
    identity['model'] = resolved_model or checkpoint_identity(model_path(config['model']))
    identity['code_sha256'] = {name: digest(ROOT / name) for name in CODE}
    return identity

def initial_ledger(manifest):
    return {'schema_version': 1, 'manifest_sha256': fingerprint(manifest), 'runs': {
        row['run_id']: {stage: {'state': 'pending'} for stage in row['expected_stages']}
        for row in manifest['jobs']
    }}

# 3. Frozen partitions and training-derived fixtures

def source_partition(config, run_identity, source):
    protocol, context = config['dataset_protocol'], config['context']
    directory = DATA / protocol
    manifest = read_json(directory/'split-manifest.json')
    if manifest['protocol'] != protocol or manifest['target_validation_fraction'] != config['validation_fraction']:
        raise ValueError('Requested protocol or validation fraction differs from frozen split')
    path = model_input_path(protocol, context, source)
    if file_sha(path) != run_identity[f'{source}_sha256']:
        raise ValueError(f'Input file fingerprint mismatch: {path}')
    by_id = {}
    for row in read_json(path):
        derived = identity(source, row['filename'], row['text'])
        doc_id = derived['doc_id']
        meta = manifest['documents'].get(doc_id)
        if (doc_id in by_id or meta is None or any(row.get(k, v) != v for k, v in derived.items())
                or meta['text_sha256'] != derived['text_sha256'] or meta['label'] != row['label']
                or meta['source_split'] != source or meta['filename'] != row['filename']):
            raise ValueError(f'Invalid frozen document join: {row["filename"]}')
        if context in STRATEGIES and row.get('chunk_strategy') != context:
            raise ValueError(f'Chunk strategy differs for {doc_id}')
        by_id[doc_id] = {**row, **derived, **{k: meta[k] for k in
                           ('group_id', 'original_cross_test_group', 'test_duplicate_group', 'partition')}}
    expected = manifest['partition_ids']['test'] if source == 'test' else (
        manifest['partition_ids']['train'] + manifest['partition_ids']['validation'])
    if set(expected) != set(by_id) or len(expected) != len(by_id):
        raise ValueError('Input membership differs from frozen split')
    if f'{source}_chunk_compatibility_sha256' in run_identity:
        spans_path, metadata = compatibility_paths(config['model'], context, source)
        receipt = read_json(metadata)
        spans = read_json(spans_path)
        if (file_sha(metadata) != run_identity[f'{source}_chunk_compatibility_sha256']
                or file_sha(spans_path) != receipt['sha256'] or spans.keys() != by_id.keys()):
            raise ValueError('Compatibility spans do not match frozen source membership')
        for doc_id, row in by_id.items():
            row['chunks'] = [dict(index=i, start=a, end=b, text=row['text'][a:b],
                                  token_counts={config['model']: n})
                             for i, (a, b, n) in enumerate(spans[doc_id])]
    return manifest, by_id


def training_partitions(config, run_identity):
    # Read the fitting pool once. No test corpus is opened in this phase.
    protocol = config['dataset_protocol']
    manifest, by_id = source_partition(config, run_identity, 'train')
    fit, val = ([by_id[i] for i in manifest['partition_ids'][role]] for role in ('train', 'validation'))
    if any(r['partition'] != 'train' for r in fit) or any(r['partition'] != 'validation' for r in val):
        raise ValueError('Unexpected train/validation membership')
    test_ids = set(manifest['partition_ids']['test'])
    if any(r['doc_id'] in test_ids for r in (*fit, *val)):
        raise ValueError('A test record entered the fitting pool')
    train_groups = {r['group_id'] for r in fit}
    val_groups = {r['group_id'] for r in val}
    if train_groups & val_groups:
        raise ValueError('A duplicate group crosses train and validation')
    if protocol == 'clean' and (train_groups | val_groups) & {
            manifest['documents'][doc_id]['group_id'] for doc_id in test_ids}:
        raise ValueError('A clean fitting-pool group touches test')
    return fit, val

def sample(rows, n, seed):
    import numpy as np

    if n >= len(rows):
        return rows
    # Include the longest examples and distribute the remainder across length
    # quantiles, selecting deterministically from the frozen fit/validation role.
    ordered = sorted(rows, key=lambda r: (len(r['text']), r['doc_id']))
    anchors = [ordered[-1]]
    if n > 2 and 'chunks' in rows[0]:
        widest = max(rows, key=lambda r: (len(r['chunks']), len(r['text']), r['doc_id']))
        if widest is not anchors[0]:
            anchors.append(widest)
    if n > 3:
        other_language = next((r for r in reversed(ordered) if r['language'] != anchors[0]['language']), None)
        if other_language is not None and other_language not in anchors:
            anchors.append(other_language)
    pool = [r for r in ordered if r not in anchors]
    rng = random.Random(seed)
    bins = np.array_split(np.arange(len(pool)), n-len(anchors)) if n > len(anchors) else []
    selected = [*anchors, *[pool[int(rng.choice(bucket))] for bucket in bins]]
    return sorted(selected, key=lambda r: r['doc_id'])


def fixture_config(config, fit, val, updates, epochs):
    seed = config['seed']
    fitted = sample(fit, 8 * (updates + 4 if updates else 1) + 1, seed)
    held_groups = {row['group_id'] for row in fitted}
    held_out = sample([row for row in fit if row['group_id'] not in held_groups], 8, seed + 1)
    # Match validation documents across representations within each protocol.
    by_label = {label: sorted((row for row in val if row['label'] == label), key=lambda row: row['doc_id'])
                for label in LABELS}
    rng = random.Random(seed)
    per_class = 8 if updates else 2
    validation = [row for rows in by_label.values() for row in rng.sample(rows, per_class)]
    return {**config, 'epochs': epochs, 'smoke_fixture': {
        'benchmark_updates': updates, 'fit_ids': [r['doc_id'] for r in fitted],
        'validation_ids': [r['doc_id'] for r in validation],
        'evaluation_ids': [r['doc_id'] for r in held_out],
    }}


def fixture_partitions(config, fit, val):
    fixture = config['smoke_fixture']
    fit_pool, val_pool = ({row['doc_id']: row for row in rows} for rows in (fit, val))
    fitting = [fit_pool[i] for i in fixture['fit_ids']]
    validation = [val_pool[i] for i in fixture['validation_ids']]
    evaluation = [fit_pool[i] for i in fixture['evaluation_ids']]
    groups = [{row['group_id'] for row in rows} for rows in (fitting, validation, evaluation)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError('A duplicate group crosses smoke fixture partitions')
    return fitting, validation, evaluation

# 4. Document representation, tokenisation and collation

class EncodedDataset:
    def __init__(self, rows, tokenizer, reference, config):
        self.rows = rows
        self.examples, self.metadata = [], []
        cap = config['max_length']
        context, name = config['context'], config['model']
        self.model_name = name
        for left in range(0, len(rows), 128):
            batch = rows[left:left+128]
            texts = [r['text'] for r in batch]
            full_tokens = tokenizer(texts, truncation=False, verbose=False).input_ids
            reference_tokens = full_tokens if name == 'bert' else reference(
                texts, truncation=False, verbose=False).input_ids
            chunk_lists = [[c['text'] for c in r['chunks']] if context in STRATEGIES else [r['text']] for r in batch]
            encoded = dict(tokenizer([text for chunks in chunk_lists for text in chunks],
                                truncation=(context == 'truncated'), max_length=cap if context == 'truncated' else None,
                                return_offsets_mapping=context == 'truncated', verbose=False))
            token_spans = encoded.pop('offset_mapping', None)
            offset = 0
            for row, chunks, full, bert in zip(batch, chunk_lists, full_tokens, reference_tokens):
                end = offset + len(chunks)
                sequences = [{k: v[i] for k, v in encoded.items()} for i in range(offset, end)]
                lengths = [len(seq['input_ids']) for seq in sequences]
                if not lengths or max(lengths) > cap:
                    raise ValueError(f'{row["doc_id"]} exceeds verified {context} cap {cap}: {lengths}')
                if context in STRATEGIES:
                    original = ''.join(chunks)
                    if original != row['text'] or lengths != [c['token_counts'][name] for c in row['chunks']]:
                        raise ValueError(f'Chunk reconstruction or budget differs: {row["doc_id"]}')
                if context == 'full-context' and sequences[0]['input_ids'] != full:
                    raise ValueError('Native full context must preserve all tokens')
                count_families = [key for key, rx in FAMILIES.items() if rx.search(row['text'])]
                labels = LABEL_MAP[row['label']]
                special = tokenizer.num_special_tokens_to_add()
                truncated = context == 'truncated' and len(full) > cap
                original_content = len(full) - special
                covered = lengths[0] - special if truncated else original_content
                span = [0, len(row['text'])]
                if truncated:
                    visible = [pair for pair in token_spans[offset] if pair[1] > pair[0]]
                    span = [min(a for a, _ in visible), max(b for _, b in visible)] if visible else [0, 0]
                offset = end
                self.examples.append((sequences, labels))
                self.metadata.append({
                    **{k: row[k] for k in ('doc_id', 'filename', 'label', 'language', 'source_split',
                                           'group_id', 'original_cross_test_group', 'test_duplicate_group',
                                           'text_sha256')},
                    'generator': row['model'], 'reference_bert_tokens': len(bert), 'original_tokens': len(full),
                    'visible_tokens': sum(lengths), 'chunk_count': len(lengths),
                    'original_encoder_tokens': len(full), 'original_content_tokens': original_content,
                    'processed_encoder_tokens': sum(lengths), 'covered_source_tokens': covered,
                    'source_characters': len(row['text']),
                    'processed_character_span': span if context not in STRATEGIES else None,
                    'truncated': truncated,
                    'content_coverage': covered / max(1, original_content) if truncated else 1.0,
                    'own_class_family': row['label'] in count_families, 'ambiguous_mentions': len(count_families) > 1,
                })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class Collator:
    def __init__(self, tokenizer, window=None):
        self.tokenizer = tokenizer
        self.window = window

    def __call__(self, examples):
        flat, indices, counts, labels = [], [], [], []
        for i, (sequences, label) in enumerate(examples):
            flat.extend(sequences)
            indices.extend([i] * len(sequences))
            counts.append(len(sequences))
            labels.append(label)
        inputs = dict(self.tokenizer.pad(flat, padding=True, pad_to_multiple_of=self.window or 8, return_tensors='pt'))
        if self.window:
            if not torch.all(inputs['input_ids'][:, 0] == self.tokenizer.cls_token_id):
                raise ValueError('Longformer global token is not CLS')
            global_mask = torch.zeros_like(inputs['attention_mask'])
            global_mask[:, 0] = 1
            if (global_mask > inputs['attention_mask']).any() or inputs['input_ids'].shape[1] % self.window:
                raise ValueError('Invalid Longformer masks or window padding')
            inputs['global_attention_mask'] = global_mask
        token_count = int(inputs['attention_mask'].sum())
        return inputs, torch.tensor(indices), torch.tensor(counts), torch.tensor(labels), token_count

# 5. Local encoder loading and model-specific handling

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # The seed controls sampling and initialization. GPU kernels using atomic
    # reductions need not yield bitwise-identical results.
    torch.backends.cudnn.benchmark = False


def load_model(name):
    from transformers import AutoConfig, AutoModelForSequenceClassification, LongformerConfig
    from transformers import LongformerForSequenceClassification

    path = model_path(name)
    labels = dict(num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_MAP)
    if name != 'longformer':
        # This local mDeBERTa archive stores FP16 tensors. Keep FP32 parameter
        # and AdamW state storage when using BF16 autocast on the A40.
        storage = {'dtype': torch.float32} if name == 'mdeberta' else {}
        model, info = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, output_loading_info=True, **storage, **labels)
        missing = [key for key in info['missing_keys'] if key.startswith(model.base_model_prefix + '.')]
        if missing or info['mismatched_keys'] or info.get('error_msgs'):
            raise RuntimeError(f'Local encoder backbone did not fully load: {info}')
        if name == 'mdeberta':
            expected_new = {'classifier.weight', 'classifier.bias', 'pooler.dense.weight', 'pooler.dense.bias'}
            if set(info['missing_keys']) != expected_new:
                raise ValueError(f'Unexpected mDeBERTa head provenance: {info["missing_keys"]}')
            # Transformers 5.8.1's automatic missing-head initialization
            # produced a nonfinite classifier with this older archive.
            with torch.no_grad():
                for layer in (model.pooler.dense, model.classifier):
                    torch.nn.init.normal_(layer.weight, mean=0., std=model.config.initializer_range)
                    torch.nn.init.zeros_(layer.bias)
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('mDeBERTa requires FP32 parameter storage with BF16 autocast')
        return model
    source = AutoConfig.from_pretrained(path, local_files_only=True)
    if source.model_type != 'xlm-roberta' or source.architectures != ['LongModelForMaskedLM']:
        raise ValueError('Unexpected local XLM-R Longformer identity')
    config_fields = ('vocab_size', 'hidden_size', 'num_hidden_layers', 'num_attention_heads',
                     'intermediate_size', 'hidden_act', 'hidden_dropout_prob', 'attention_probs_dropout_prob',
                     'max_position_embeddings', 'type_vocab_size', 'initializer_range', 'layer_norm_eps',
                     'attention_window', 'pad_token_id', 'bos_token_id', 'eos_token_id')
    config = LongformerConfig(**{k: getattr(source, k) for k in config_fields}, **labels)
    model = LongformerForSequenceClassification(config)
    original = torch.load(path / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    state = {'longformer.' + k.removeprefix('roberta.'): v for k, v in original.items()
             if k.startswith('roberta.') and k != 'roberta.embeddings.position_ids'}
    extra_source = set(original) - {k.replace('longformer.', 'roberta.', 1) for k in state}
    if any(k != 'roberta.embeddings.position_ids' and not k.startswith('lm_head.') for k in extra_source):
        raise ValueError(f'Unexpected unmapped Longformer weights: {extra_source}')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != {k for k in model.state_dict() if k.startswith('classifier.')}:
        raise ValueError(f'Incomplete sparse backbone mapping: {missing}, {unexpected}')
    for layer in range(config.num_hidden_layers):
        for kind in ('query', 'key', 'value'):
            if f'longformer.encoder.layer.{layer}.attention.self.{kind}_global.weight' not in state:
                raise ValueError('Missing pretrained global projection')
    return model

# 6. Document heads, masked aggregation and inference

def mean_logits(logits, indices, counts):
    sums = logits.new_zeros((len(counts), logits.shape[-1])).index_add(0, indices, logits.float())
    return sums / counts.unsqueeze(-1)


def padded_chunks(values, indices, counts):
    starts = counts.cumsum(0) - counts
    position = torch.arange(len(indices), device=indices.device) - starts[indices]
    width = int(counts.max())
    mask = torch.arange(width, device=indices.device)[None, :] < counts[:, None]
    return values.new_zeros((len(counts), width, values.shape[-1])).index_put((indices, position), values), mask


def smooth_evidence(logits, indices, counts, beta):
    evidence, mask = padded_chunks(F.log_softmax(logits.float(), dim=-1), indices, counts)
    pooled = (torch.logsumexp((beta*evidence).masked_fill(~mask[:, :, None], -torch.inf), dim=1)
              - counts.float().log()[:, None])/beta
    return F.log_softmax(pooled, dim=-1)


def ordinal_classes(cumulative, floor):
    return torch.cat((1-cumulative[:, :1], cumulative[:, :-1]-cumulative[:, 1:],
                      cumulative[:, -1:]), dim=-1).clamp_min(floor)


def configure_head(model, config):
    aggregation = config['aggregation']
    if aggregation == 'mean-logits':
        return model
    model.document_aggregation = aggregation
    model.document_parameters = config['aggregation_parameters']
    if aggregation == 'smooth-evidence':
        return model
    width = getattr(model.classifier, 'in_features', model.config.hidden_size)
    if aggregation == 'attention':
        model.chunk_gate = torch.nn.Linear(width, 1)
    elif aggregation.startswith('ordinal-'):
        model.ordinal_score = torch.nn.Linear(width, 1)
        model.ordinal_increments = torch.nn.Parameter(torch.zeros(2))
        model.classifier.requires_grad_(False)
    else:
        params = model.document_parameters
        width_out = params['width']
        model.chunk_projection = torch.nn.Linear(width, width_out)
        layer = torch.nn.TransformerEncoderLayer(width_out, params['heads'], 2*width_out,
                                                dropout=params['dropout'], batch_first=True, norm_first=True)
        model.cross_chunk = torch.nn.TransformerEncoder(layer, params['layers'], enable_nested_tensor=False)
        model.document_classifier = torch.nn.Linear(width_out, len(LABELS))
        model.classifier.requires_grad_(False)
    return model


def hidden_at_classifier(model, inputs, dtype):
    features = []

    def collect(_module, args):
        x = args[0]
        features.append(x[:, 0] if x.ndim == 3 else x)

    handle = model.classifier.register_forward_pre_hook(collect)
    try:
        with torch.autocast('cuda', dtype=dtype, enabled=dtype is not None):
            logits = model(**inputs).logits
    finally:
        handle.remove()
    if len(features) != 1 or features[0].ndim != 2:
        raise ValueError('Expected exactly one pooled representation per chunk')
    return logits.float(), features[0].float()


def pool_learned(model, raw, hidden, indices, counts):
    kind = model.document_aggregation
    aux = {}
    if kind == 'attention':
        gate, mask = padded_chunks(model.chunk_gate(hidden), indices, counts)
        weights = gate.squeeze(-1).masked_fill(~mask, -torch.inf).softmax(dim=1)[mask]
        pooled = mean_logits(raw*weights[:, None], indices, torch.ones_like(counts))
        aux['attention_weight'] = weights
    elif kind.startswith('ordinal-'):
        increments = F.softplus(model.ordinal_increments)
        thresholds = torch.cat((increments.new_zeros(1), increments.cumsum(0)))
        thresholds = thresholds - thresholds.mean()
        chunk_q = (model.ordinal_score(hidden) - thresholds).sigmoid()
        if kind == 'ordinal-mean':
            q = mean_logits(chunk_q, indices, counts)
        else:
            values, mask = padded_chunks(chunk_q, indices, counts)
            q = values.masked_fill(~mask[:, :, None], 0).amax(dim=1)
        floor = model.document_parameters['probability_floor']
        pooled = ordinal_classes(q, floor).log()
        raw = ordinal_classes(chunk_q, floor).log()
        aux.update(ordinal_cumulative=q, chunk_ordinal_cumulative=chunk_q)
    else:
        independent = model.chunk_projection(hidden)
        padded, mask = padded_chunks(independent, indices, counts)
        pos = torch.arange(padded.shape[1], device=padded.device, dtype=torch.float32)
        freq = torch.exp(-math.log(10000)*torch.arange(0, padded.shape[2], 2, device=padded.device)/padded.shape[2])
        phase = pos[:, None]*freq[None, :]
        order = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        contextual = model.cross_chunk(padded+order, src_key_padding_mask=~mask)
        pooled = model.document_classifier(contextual.masked_fill(~mask[:, :, None], 0).sum(1)/counts[:, None])
        raw = model.document_classifier(independent)
    return pooled, raw, aux


def forward(model, batch, dtype, *, retain_chunks=False, auxiliary=False):
    inputs, indices, counts, labels, tokens = batch
    inputs = {k: v.to('cuda', non_blocking=True) for k, v in inputs.items()}
    indices, counts = (t.cuda(non_blocking=True) for t in (indices, counts))
    aggregation = getattr(model, 'document_aggregation', 'mean-logits')
    aux = {}
    if aggregation in ('mean-logits', 'smooth-evidence'):
        with torch.autocast('cuda', dtype=dtype, enabled=dtype is not None):
            raw = model(**inputs).logits.float()
        logits = mean_logits(raw, indices, counts) if aggregation == 'mean-logits' else smooth_evidence(
            raw, indices, counts, model.document_parameters['beta'])
    else:
        raw, hidden = hidden_at_classifier(model, inputs, dtype)
        logits, raw, aux = pool_learned(model, raw, hidden, indices, counts)
    result = logits, labels.cuda(non_blocking=True), tokens
    return (*result, *((raw,) if retain_chunks else ()), *((aux,) if auxiliary else ()))


def document_loss(logits, labels, aux):
    if 'ordinal_cumulative' not in aux:
        return F.cross_entropy(logits, labels, reduction='sum')
    q = aux['ordinal_cumulative']
    cutoffs = torch.arange(1, len(LABELS), device=q.device)
    targets = (labels[:, None] >= cutoffs).float()
    return F.binary_cross_entropy(q, targets, reduction='sum')/len(cutoffs)


def loader(dataset, batch_size, collator, seed=None):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=seed is not None, generator=generator,
                      collate_fn=collator, pin_memory=True)


def evaluate(model, dataset, batch, collator, dtype, role, *, strata=True, collect=True):
    model.eval()
    torch.cuda.synchronize()
    start = time.monotonic()
    outputs, truth, batches, chunk_logits, auxiliary = [], [], [], [], {}
    chunks = collect and 'chunks' in dataset.rows[0]
    with torch.inference_mode():
        for index, item in enumerate(loader(dataset, batch, collator)):
            batch_start = time.monotonic()
            logits, labels, tokens, *extra = forward(model, item, dtype, retain_chunks=chunks, auxiliary=True)
            outputs.append(logits.cpu())
            truth.append(labels.cpu())
            if chunks:
                chunk_logits.extend(extra[0].cpu().tolist())
            for name, value in extra[-1].items():
                auxiliary.setdefault(name, []).extend(value.cpu().tolist())
            batches.append({'index': index, 'documents': len(labels), 'sequences': len(item[1]),
                            'processed_encoder_tokens': tokens, 'padded_token_slots': item[0]['input_ids'].numel(),
                            'seconds': time.monotonic() - batch_start})
    logits = torch.cat(outputs)
    logp = F.log_softmax(logits, dim=-1)
    y = torch.cat(truth).numpy()
    p = logp.exp().numpy()
    lp = logp.numpy()
    metrics = scores(y, p, log_probs=lp)
    rows = []
    if collect:
        batch_indices = (item['index'] for item in batches for _ in range(item['documents']))
        offset = 0
        for doc, (raw, meta, y_i, z_i, p_i, batch_i) in enumerate(zip(
                dataset.rows, dataset.metadata, y, logits.tolist(), p.tolist(), batch_indices)):
            prediction = dict(meta, role=role, batch_index=batch_i, true_label_id=int(y_i),
                              predicted_label=LABELS[int(np.argmax(z_i))], logits=z_i, probabilities=p_i)
            if 'ordinal_cumulative' in auxiliary:
                prediction['ordinal_cumulative_probabilities'] = auxiliary['ordinal_cumulative'][doc]
            if chunks:
                prediction['chunk_predictions'] = [
                    {'index': chunk['index'], 'source_characters': [chunk['start'], chunk['end']],
                     'encoder_tokens': chunk['token_counts'][dataset.model_name],
                     'logits': chunk_logits[offset + i],
                     **({'attention_weight': auxiliary['attention_weight'][offset+i]}
                        if 'attention_weight' in auxiliary else {}),
                     **({'ordinal_cumulative_probabilities': auxiliary['chunk_ordinal_cumulative'][offset+i]}
                        if 'chunk_ordinal_cumulative' in auxiliary else {})}
                    for i, chunk in enumerate(raw['chunks'])
                ]
                offset += len(raw['chunks'])
            rows.append(prediction)
    if strata:
        categories = {
            'language': [r['language'] for r in rows], 'generator': [r['generator'] for r in rows],
            'bert_length': ['over-512' if r['reference_bert_tokens'] > 512 else 'at-most-512' for r in rows],
            'original_cross_test_group': [str(r['original_cross_test_group']).lower() for r in rows],
            'test_duplicate_group': [str(r['test_duplicate_group']).lower() for r in rows],
            'own_class_family': [str(r['own_class_family']).lower() for r in rows],
            'ambiguous_mentions': [str(r['ambiguous_mentions']).lower() for r in rows],
        }
        for kind, values in categories.items():
            array = np.asarray(values)
            metrics[f'by_{kind}'] = {key: scores(y[array == key], p[array == key], log_probs=lp[array == key])
                                     for key in sorted(set(values))}
        group_sizes = Counter(r['group_id'] for r in rows)
        weights = [1 / group_sizes[r['group_id']] for r in rows]
        metrics['group_weighted'] = scores(y, p, log_probs=lp, weights=weights)
    timed = time.monotonic() - start
    metrics.update(objective=metrics['nll'], seconds=timed, documents_per_second=len(y)/timed,
                   batch_forward_seconds=sum(item['seconds'] for item in batches),
                   processed_encoder_tokens=sum(item['processed_encoder_tokens'] for item in batches))
    return metrics, rows, batches

def usage(dataset):
    meta = dataset.metadata
    return dict(documents=len(meta), chunks=sum(r['chunk_count'] for r in meta),
                visible_tokens=sum(r['visible_tokens'] for r in meta),
                mean_content_coverage=float(np.mean([r['content_coverage'] for r in meta])),
                truncation_rate=float(np.mean([r['truncated'] for r in meta])))


def smoke_forward_equivalence(model, dataset, collator, dtype):
    model.eval()
    sequences, label = dataset[0]
    item = collator([(sequences[:1], label)])
    with torch.inference_mode():
        pooled, truth, _ = forward(model, item, dtype)
        with torch.autocast('cuda', dtype=dtype, enabled=dtype is not None):
            ordinary = model(**{key: x.cuda() for key, x in item[0].items()}).logits.float()
        torch.testing.assert_close(pooled, ordinary)
        torch.testing.assert_close(F.cross_entropy(pooled, truth), F.cross_entropy(ordinary, truth))

# 7. Checkpoint selection and interrupted-run recovery

def improvements(validation, selected, trackers, delta):
    captures = {}
    meaningful = False
    for name, (direction, getter) in SELECTION.items():
        value = getter(validation)
        previous = selected.get(name)
        sign = 1 if direction == 'maximize' else -1
        if previous is None or sign * (value - previous['value']) > 0:
            captures[name] = value
        if name != 'cost' and (name not in trackers or sign * (value - trackers[name]) >= delta):
            trackers[name] = value
            meaningful = True
    return captures, meaningful

def atomic_torch(path, value, *, checksum=False):
    temp = path.with_suffix(path.suffix + '.tmp')
    try:
        digest = None
        if checksum:
            hasher = hashlib.sha256()
            with temp.open('wb') as stream:
                class HashingWriter:
                    def write(self, data):
                        hasher.update(data)
                        return stream.write(data)

                    def flush(self):
                        stream.flush()

                torch.save(value, HashingWriter())
            digest = hasher.hexdigest()
        else:
            torch.save(value, temp)
        os.replace(temp, path)
        return digest
    finally:
        temp.unlink(missing_ok=True)


def relink(path, target):
    if path.exists() and path.samefile(target):
        return
    temp = path.with_suffix(path.suffix + '.link')
    try:
        temp.unlink(missing_ok=True)
        os.link(target, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def publish_index(out, selected, job):
    public = {}
    for name, item in selected.items():
        source = out / item['snapshot']
        if not source.is_file():
            raise FileNotFoundError(source)
        relink(out / CHECKPOINTS[name], source)
        public[name] = {**item, 'path': CHECKPOINTS[name], 'size_bytes': source.stat().st_size,
                        'selection': SELECTION[name][0], 'rule_id': 'argmax', 'tie': 'earliest'}
    write_json(out/'checkpoint-index.json', {'schema_version': 1, 'key': job['key'],
                                             'label_order': list(LABELS), 'criteria': public})
    active = {item['snapshot'] for item in selected.values()}
    for path in out.glob('.best-epoch-*.pt'):
        if path.name not in active:
            path.unlink()


def torch_state(model, job, epoch):
    return {'state_dict': model.state_dict(), 'schema_version': 1, 'epoch': epoch,
            'key': job['key'], 'config': job['config'], 'identity': job['identity']}


def rng_state():
    algorithm, words, position, has_gauss, cached_gaussian = np.random.get_state()
    numpy_state = algorithm, words.tolist(), int(position), int(has_gauss), float(cached_gaussian)
    return dict(python=random.getstate(), numpy=numpy_state,
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python'])
    algorithm, words, *suffix = state['numpy']
    np.random.set_state((algorithm, np.asarray(words, dtype=np.uint32), *suffix))
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


def checkpoint_progress(history, selected, trackers):
    # Resume metadata must round-trip with the restricted weights-only loader.
    # Metrics from NumPy can be JSON-compatible subclasses of a Python float.
    return json.loads(json.dumps(dict(history=history, selected=selected, trackers=trackers), allow_nan=False))


def load_checkpoint(path, job):
    checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if checkpoint['key'] != job['key'] or checkpoint['config'] != job['config'] or checkpoint['identity'] != job['identity']:
        raise ValueError(f'Checkpoint identity mismatch: {path}')
    return checkpoint


def verify_checkpoint(model, path, job):
    start = time.monotonic()
    checkpoint = load_checkpoint(path, job)
    weights = checkpoint
    if 'weight_reference' in checkpoint:
        ref = checkpoint['weight_reference']
        source = path.parent / snapshot_name(checkpoint['epoch'])
        if (path.name != LAST_STATE or ref['snapshot'] != source.name or source.is_symlink()
                or file_sha(source) != ref['weights_sha256']):
            raise ValueError(f'Invalid latest weight reference: {path}')
        weights = load_checkpoint(source, job)
        if weights['epoch'] != checkpoint['epoch']:
            raise ValueError(f'Latest weight reference has a different epoch: {source}')
    model.load_state_dict(weights['state_dict'])
    torch.cuda.synchronize()
    return checkpoint, time.monotonic() - start


def save_resume_state(path, model, job, epoch, state, reference):
    payload = torch_state(model, job, epoch)
    if reference is not None:
        del payload['state_dict']
        payload['weight_reference'] = reference
    atomic_torch(path, {**payload, **state})

@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Run is owned by another active process: {out}') from error
        yield

# 8. Optimiser, scheduler and training loop

def update_optimizer(model, optimizer, scaler, scheduler, n_docs, clip):
    scaler.unscale_(optimizer)
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(n_docs)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    if not torch.isfinite(grad_norm) and not scaler.is_enabled():
        raise FloatingPointError('Nonfinite gradient norm')
    old_scale = scaler.get_scale()
    optimizer.step() if not scaler.is_enabled() else scaler.step(optimizer)
    scaler.update()
    advanced = scaler.get_scale() >= old_scale
    if advanced:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return advanced, float(grad_norm)

def train(model, job, out, datasets, collator, dtype, smoke, benchmark, resume, start):
    c = job['config']
    fit, val, train_eval = datasets
    batch, accum = c['batch_size'], c['gradient_accumulation_steps']
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'], fused=True)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    steps_per_epoch = math.ceil(math.ceil(len(fit)/batch)/accum)
    total_steps = c['epochs'] * steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, int(c['warmup_fraction'] * total_steps), total_steps)
    history, selected, trackers = [], {}, {}
    stale, start_epoch, total_updates = 0, 1, 0
    last = out / LAST_STATE
    if resume:
        for temp in (last.with_suffix('.pt.tmp'), *out.glob('.best-epoch-*.pt.tmp')):
            temp.unlink(missing_ok=True)
    if resume and last.is_file():
        state, _ = verify_checkpoint(model, last, job)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'])
        history, selected, trackers = state['history'], state['selected'], state['trackers']
        stale, start_epoch, total_updates = state['stale'], state['epoch'] + 1, state['optimizer_updates']
        publish_index(out, selected, job)
        del state
    elif resume and (out/'checkpoint-index.json').exists():
        raise ValueError('Checkpoint index exists without resumable state')
    if resume:
        committed = {entry['validation_predictions']['file']: entry for entry in history}
        for path in out.glob('validation-predictions-epoch-*.json'):
            if path.name not in committed:
                # Only epochs in the last atomically committed state are durable.
                path.unlink()
        for name, entry in committed.items():
            verified_prediction(out / name, entry['validation_predictions'],
                                ids=[row['doc_id'] for row in val.rows],
                                role='validation', key=job['key'], epoch=entry['epoch'])
    if smoke and c['aggregation'] == 'mean-logits':
        smoke_forward_equivalence(model, fit, collator, dtype)
    stop = 'epoch-limit'
    for epoch in range(start_epoch, c['epochs'] + 1):
        if stale >= c['patience']:
            stop = 'patience'
            break
        model.train()
        train_batches = loader(fit, batch, collator, c['seed'] + epoch)
        optimizer.zero_grad(set_to_none=True)
        train_start = time.monotonic()
        objective, count, pending, tokens, updates, skipped = 0., 0, 0, 0, 0, 0
        effective_histogram, lr_first, steady_start = Counter(), optimizer.param_groups[0]['lr'], None
        steady_docs, steady_tokens, steady_updates = 0, 0, 0
        gradient_norm = None
        global_gradient_norm = None
        for step, item in enumerate(train_batches, 1):
            logits, labels, visible, aux = forward(model, item, dtype, auxiliary=True)
            loss = document_loss(logits, labels, aux)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite document objective')
            scaler.scale(loss).backward()
            n = len(labels)
            objective += float(loss.detach())
            pending += n
            count += n
            tokens += visible
            if steady_start is not None:
                steady_docs += n
                steady_tokens += visible
            if step % accum == 0 or step == len(train_batches):
                if smoke and c['model'] == 'longformer' and global_gradient_norm is None:
                    gradient = model.longformer.encoder.layer[0].attention.self.value_global.weight.grad
                    global_gradient_norm = float(gradient.float().norm()) if gradient is not None else 0.
                    if not math.isfinite(global_gradient_norm) or global_gradient_norm <= 0:
                        raise FloatingPointError('Longformer global attention projection has no finite signal')
                advanced, gradient_norm = update_optimizer(model, optimizer, scaler, scheduler, pending, c['clip_grad_norm'])
                effective_histogram[str(pending)] += 1
                pending = 0
                updates += int(advanced)
                skipped += int(not advanced)
                if steady_start is not None:
                    steady_updates += int(advanced)
                elif benchmark and updates >= 4:
                    torch.cuda.synchronize()
                    steady_start = time.monotonic()
                if updates % 10 == 0 or step == len(train_batches):
                    current = dict(epoch=epoch, epochs=c['epochs'], step=step, steps=len(train_batches),
                                   updates=updates, documents=count, time_utc=timestamp(), stage='train', phase='train')
                    write_json(out/'current-progress.json', current)
                    LOG.info('epoch %d/%d batch %d/%d optimizer %d documents %d',
                             epoch, c['epochs'], step, len(train_batches), updates, count)
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - train_start
        steady_seconds = time.monotonic() - steady_start if steady_start is not None else None
        if updates == 0 or scheduler.last_epoch != total_updates + updates:
            raise AssertionError('No optimizer updates or scheduler advanced incorrectly')
        total_updates += updates
        write_json(out/'current-progress.json', dict(epoch=epoch, epochs=c['epochs'], time_utc=timestamp(), stage='validation', phase='train'))
        validation, rows, timings = evaluate(model, val, batch, collator, dtype, 'validation')
        comparable_train, _, _ = evaluate(model, train_eval, batch, collator, dtype, 'train',
                                           strata=False, collect=False)
        captures, meaningful = improvements(validation, selected, trackers, c['min_delta'])
        stale = 0 if meaningful else stale + 1
        checkpoint_start = time.monotonic()
        reference = None
        selection_bytes = 0
        if captures:
            snapshot = snapshot_name(epoch)
            weights_sha256 = atomic_torch(out/snapshot, torch_state(model, job, epoch), checksum=True)
            reference = dict(snapshot=snapshot, weights_sha256=weights_sha256)
            selection_bytes = (out/snapshot).stat().st_size
        predictions = f'validation-predictions-epoch-{epoch}.json'
        validation_artifact = save_predictions(
            out / predictions, job, rows, timings, role='validation', epoch=epoch, fixture=smoke,
            checkpoint_sha256=reference['weights_sha256'] if reference else None)
        if reference is not None:
            for criterion, value in captures.items():
                selected[criterion] = dict(epoch=epoch, value=value, **reference,
                                           predictions=predictions, predictions_sha256=validation_artifact['sha256'])
        # Keep the checkpoint metadata transactional. Report last-state saving
        # separately in the progress report, since it is self-referential.
        entry = dict(epoch=epoch, train_objective=objective/count, train_eval=comparable_train, validation=validation,
                     validation_predictions=validation_artifact,
                     train_seconds=train_seconds, documents=count, tokens=tokens, successful_updates=updates,
                     skipped_updates=skipped, total_updates=total_updates, last_gradient_norm=gradient_norm,
                     smoke_global_attention_gradient_norm=global_gradient_norm,
                     effective_batch_histogram=dict(effective_histogram), lr_first=lr_first,
                     lr_last=optimizer.param_groups[0]['lr'], patience_age=stale,
                     steady_seconds=steady_seconds, steady_documents=steady_docs, steady_tokens=steady_tokens,
                     steady_updates=steady_updates, selection_bytes=selection_bytes,
                     selection_save_seconds=time.monotonic()-checkpoint_start)
        history.append(entry)
        write_json(out/'current-progress.json', dict(epoch=epoch, epochs=c['epochs'], time_utc=timestamp(), stage='checkpoint', phase='train'))
        save_start = time.monotonic()
        save_resume_state(last, model, job, epoch, {'optimizer': optimizer.state_dict(),
                           'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                           'rng': rng_state(), **checkpoint_progress(history, selected, trackers),
                           'stale': stale, 'optimizer_updates': total_updates}, reference)
        publish_index(out, selected, job)
        entry['last_save_seconds'] = time.monotonic() - save_start
        entry['last_bytes'] = last.stat().st_size
        entry['last_reuses_selection'] = reference is not None
        write_json(out/'training-history.json', {'history': history, 'selected': selected, 'fixture': smoke})
        LOG.info('epoch %d objective %.6f val nll %.6f macro F1 %.6f argmax cost %.6f elapsed %.2fs',
                 epoch, entry['train_objective'], validation['nll'], validation['macro']['f1'],
                 validation['mean_realized_cost'], train_seconds)
        if stale >= c['patience']:
            stop = 'patience'
            break
    reload_seconds = None
    if smoke:
        best = selected['macro-f1']
        checkpoint, reload_seconds = verify_checkpoint(model, out/CHECKPOINTS['macro-f1'], job)
        check, predictions, _ = evaluate(model, val, batch, collator, dtype, 'validation', strata=False)
        prior = prediction_rows(out / best['predictions'])
        if (checkpoint['epoch'] != best['epoch'] or not np.allclose(
                [r['logits'] for r in predictions], [r['logits'] for r in prior], rtol=1e-5, atol=1e-5)
                or abs(check['nll'] - history[best['epoch']-1]['validation']['nll']) > 1e-6):
            raise AssertionError('Saved validation logits or NLL failed reload equivalence')
    report = dict(schema_version=2, key=job['key'], history=history, checkpoints=selected,
                  stop_reason=stop, fixture=smoke, benchmark_updates=benchmark or None,
                  reload_seconds=reload_seconds, coverage={name: usage(ds) for name, ds in
                                                           zip(('train','validation','train_eval'), datasets)},
                  start_utc=start[0], end_utc=timestamp(), duration_seconds=time.monotonic()-start[1],
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), completed=True)
    report['checkpoint_index_sha256'] = file_sha(out/'checkpoint-index.json')
    report['checkpoint_storage'] = dict(
        distinct_weight_bytes=sum((out/name).stat().st_size for name in {v['snapshot'] for v in selected.values()}),
        resume_bytes=last.stat().st_size)
    write_json(out/'train-report.json', report)
    return report

# 9. Frozen checkpoint evaluation and retention

def frozen_evaluate(model, job, out, test, collator, dtype, start, plan):
    index = training_artifacts(out, job)
    verify_weight_links(out, index)
    expected = plan['runs'].get(job['run_id'])
    if not expected or expected['key'] != job['key'] or expected['index_sha256'] != file_sha(out/'checkpoint-index.json'):
        raise ValueError('Checkpoint selection differs from the frozen evaluation plan')
    fixture = 'smoke_fixture' in job['config']
    default_role = 'fixture-evaluation' if fixture else 'test'
    cohorts = test if isinstance(test, dict) else {default_role: test}
    primary_role = next(iter(cohorts))
    previous, results = {}, {role: {} for role in cohorts}
    for criterion, item in index['criteria'].items():
        epoch, path = item['epoch'], out / item['path']
        write_json(out/'current-progress.json', dict(stage='evaluate', criterion=criterion, epoch=epoch,
                                                     time_utc=timestamp()))
        if epoch not in previous:
            verify_start = time.monotonic()
            if file_sha(path) != item['weights_sha256']:
                raise ValueError(f'Checkpoint hash differs: {path}')
            verify_seconds = time.monotonic() - verify_start
            loaded, seconds = verify_checkpoint(model, path, job)
            if loaded['epoch'] != epoch:
                raise AssertionError('Checkpoint epoch differs from frozen index')
            previous[epoch] = {}
            for role, dataset in cohorts.items():
                metrics, rows, batches = evaluate(model, dataset, job['config']['batch_size'], collator, dtype, role)
                stem = 'test' if role == default_role else role
                prediction_path = out/f'{stem}-predictions-epoch-{epoch}.json'
                result = save_predictions(prediction_path, job, rows, batches, role=role, epoch=epoch,
                                          checkpoint_sha256=item['weights_sha256'], fixture=fixture)
                previous[epoch][role] = dict(epoch=epoch, metrics=metrics, reload_seconds=seconds, verify_seconds=verify_seconds,
                                             checkpoint_sha256=item['weights_sha256'], predictions=result['file'],
                                             predictions_sha256=result['sha256'], predictions_bytes=result['bytes'])
        for role in cohorts:
            results[role][criterion] = previous[epoch][role]
    oof = 'partition' in job['config']
    report = dict(schema_version=3 if oof else 2, key=job['key'], results=results[primary_role], primary='macro-f1',
                  fixture=fixture, evaluation_plan_key=evaluation_identity(plan, job), coverage=usage(cohorts[primary_role]),
                  start_utc=start[0], end_utc=timestamp(),
                  duration_seconds=time.monotonic()-start[1], peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  completed=True)
    if oof:
        report['prediction_roles'] = {role: {'results': results[role], 'coverage': usage(dataset)}
                                      for role, dataset in cohorts.items()}
        report['primary_role'] = primary_role
    write_json(out/'test-report.json', report)
    return report


def verify_weight_links(out, index, removable=()):
    for item in index['criteria'].values():
        paths = []
        for name in (item['snapshot'], item['path']):
            path = out/name
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f'Invalid weight path: {path}')
            if not path.exists() and name in removable:
                continue
            if path.stat().st_size != item['size_bytes']:
                raise ValueError(f'Checkpoint size differs: {path}')
            paths.append(path)
        if len(paths) == 2 and not paths[0].samefile(paths[1]):
            raise ValueError(f'Checkpoint aliases must share one physical file: {paths}')


def retention_plan(out, job, index, plan):
    report = evaluation_artifacts(out, job, index, plan)
    remove = {LAST_STATE}
    criteria = index['criteria']
    if job['config']['dataset_protocol'] == 'original':
        primary_epoch = criteria['macro-f1']['epoch']
        for item in criteria.values():
            if item['epoch'] != primary_epoch:
                remove.update((item['snapshot'], item['path']))
    return dict(schema_version=1, key=job['key'], protocol=job['config']['dataset_protocol'],
                evaluation_plan_key=report['evaluation_plan_key'], index_sha256=file_sha(out/'checkpoint-index.json'),
                test_report_sha256=file_sha(out/'test-report.json'), remove=sorted(remove))


def verified_retention(out, job, index, plan):
    marker = out/RETENTION
    if marker.is_symlink():
        raise ValueError(f'Checkpoint retention journal cannot be a symlink: {marker}')
    if not marker.exists():
        return None
    state = read_json(marker)
    if state['intent'] != retention_plan(out, job, index, plan):
        raise ValueError(f'Checkpoint retention journal differs from verified evaluation: {out}')
    if state['state'] not in ('pruning', 'complete'):
        raise ValueError(f'Invalid checkpoint retention state: {out}')
    return state


def prune_completed(out, job, plan):
    """Call with the run lock held. Recover interruptions from the journal."""
    index = training_artifacts(out, job)
    intent = retention_plan(out, job, index, plan)
    state = verified_retention(out, job, index, plan)
    verify_weight_links(out, index, removable=intent['remove'] if state else ())
    for name in intent['remove']:
        path = out/name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f'Invalid checkpoint pruning target: {path}')
        if state and state['state'] == 'complete' and path.exists():
            raise ValueError(f'Checkpoint pruning target reappeared: {path}')
    if state is None:
        if not (out/LAST_STATE).is_file():
            raise ValueError(f'Resume state is missing before retention: {out}')
        state = dict(intent=intent, state='pruning', started_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/RETENTION, state)
    for name in intent['remove']:
        (out/name).unlink(missing_ok=True)
    if state['state'] == 'pruning':
        write_json(out/RETENTION, dict(state, state='complete',
                                      completed_utc=datetime.now(timezone.utc).isoformat()))

# 10. Manifest preparation and preflight

def nvidia_smi(fields):
    command = ['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits']
    return [tuple(x.strip() for x in line) for line in csv.reader(subprocess.check_output(command, text=True).splitlines())]


def allocated_gpus(indices, *, allow_busy):
    import socket
    import torch

    job_id = os.environ.get('SLURM_JOB_ID')
    if not job_id:
        raise RuntimeError('Attach to an existing Slurm GPU allocation before running the launcher')
    job = subprocess.check_output(['scontrol', 'show', 'job', job_id, '-o'], text=True).strip()
    if 'JobState=RUNNING' not in job or torch.cuda.device_count() == 0:
        raise RuntimeError('A running allocation with visible GPUs is required')
    fields = dict(piece.split('=', 1) for piece in job.split() if '=' in piece)
    nodes = subprocess.check_output(['scontrol', 'show', 'hostnames', fields['NodeList']], text=True).splitlines()
    host = socket.gethostname().split('.')[0]
    if host not in {n.split('.')[0] for n in nodes}:
        raise RuntimeError(f'Host {host} is outside allocation {job_id}')
    gpus = {uuid: (int(physical), name, int(total), int(used))
            for physical, uuid, name, total, used in nvidia_smi('index,uuid,name,memory.total,memory.used')}
    result = {}
    for i in indices:
        if not 0 <= i < torch.cuda.device_count():
            raise ValueError(f'GPU index {i} is outside the visible allocation')
        uuid = cuda_uuid(torch, i)
        if uuid not in gpus:
            raise RuntimeError(f'Cannot map CUDA device {i} via its UUID ({uuid})')
        physical, name, total, used = gpus[uuid]
        result[i] = dict(visible_index=i, physical_index=physical, gpu_uuid=uuid, gpu=name, total_mib=total, used_mib=used,
                         slurm_job_id=job_id, allocation_visible_count=torch.cuda.device_count(),
                         allocation_end=fields['EndTime'], allocation_host=host)
    if len({gpu['gpu_uuid'] for gpu in result.values()}) != len(result):
        raise ValueError('Selected indices resolve to duplicate GPU UUIDs')
    active = active_compute_apps()
    for i, gpu in result.items():
        gpu['busy'] = gpu['gpu_uuid'] in active or gpu['used_mib'] > 512
        if gpu['busy'] and not allow_busy:
            raise RuntimeError(f'Visible GPU {i} is busy ({gpu["gpu_uuid"]}, {gpu["used_mib"]} MiB in use)')
    return result


def cuda_uuid(torch_module, index):
    value = str(getattr(torch_module.cuda.get_device_properties(index), 'uuid', ''))
    return value if value.startswith('GPU-') else f'GPU-{value}'


def active_compute_apps():
    result = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return {row[0].strip() for row in csv.reader(result.splitlines()) if len(row) == 2 and row[1].strip().isdigit()}


def duration(summary, job, phase, *, slow=False):
    c = job['config']
    fixture = c.get('smoke_fixture')
    if not fixture:
        return estimate(summary, c['dataset_protocol'], c['model'], c['context'], phase,
                        epochs=c['epochs'], slow=slow)
    measured = summary['timings'].get(f'{c["model"]}/{c["context"]}') if summary else None
    if measured is None:
        return None
    fit, val, test = (len(fixture[field]) for field in ('fit_ids', 'validation_ids', 'evaluation_ids'))
    if phase == 'train':
        return measured['startup_seconds'] + c['epochs'] * (
            fit/measured['train_docs_per_sec'] + (val + min(fit, 32))/measured['eval_docs_per_sec']
            + measured['best_write_seconds'] + measured['last_write_seconds']) + measured['reload_seconds']
    return measured['startup_seconds'] + test/measured['eval_docs_per_sec'] + 2*measured['reload_seconds']

def existing_checkpoint_bytes(out):
    seen = set()
    total = 0
    for path in [out/LAST_STATE, *out.glob('.best-epoch-*.pt')]:
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            inode = stat.st_dev, stat.st_ino
            if inode not in seen:
                total += stat.st_size
                seen.add(inode)
    return total


def preflight(root, jobs, gpus, summary, phases, *, fixture=False):
    seen = set()
    for job in jobs:
        c = job['config']
        context_key = c['dataset_protocol'], c['model'], c['context']
        if context_key not in seen:
            observed = input_identity(c, include_test=False)
            if any(job['identity'].get(k) != v for k, v in observed.items()):
                raise ValueError(f'Dataset/model/code fingerprint differs: {job["relative_path"]}')
            if summary is not None:
                benchmark_inputs = summary['training_inputs'].get('/'.join(context_key))
                inputs = {k: v for k, v in observed.items() if k != 'code_sha256'}
                if benchmark_inputs and {k: v for k, v in benchmark_inputs.items() if k != 'code_sha256'} != inputs:
                    raise ValueError(f'Benchmark does not match the current training inputs: {"/".join(context_key)}')
            seen.add(context_key)
    if summary and not summary['missing_configurations']:
        sizes = summary['timings']
        for gpu in gpus.values():
            max_peak = max(max(row['peak_gpu_allocated_bytes'] for row in sizes[f'{j["config"]["model"]}/{j["config"]["context"]}']['measured'])
                           for j in jobs)
            if gpu['total_mib']*2**20 < 1.15*max_peak:
                raise RuntimeError(f'GPU {gpu["visible_index"]} lacks measured memory headroom')
    prediction_bytes = summary.get('predictions', {}).get('estimated_bytes', [0, 0])[1] if summary and not fixture else 0
    if 'train' not in phases:
        required = 2*GIB + prediction_bytes
    elif summary and all(j['config']['model'] in summary.get('checkpoint_sizes', {}) for j in jobs):
        sizes = summary['checkpoint_sizes']
        remaining = [j for j in jobs if not completed(root, j, 'train')]
        projected = storage_budget(
            [(j['config']['dataset_protocol'], j['config']['model']) for j in jobs], len(gpus), sizes, prediction_bytes)
        remaining_sizes = [sizes[j['config']['model']] for j in remaining]
        bytes_to_barrier = sum(max(0, 3*s['weights_bytes'] + s['full_resume_bytes']
                                   - existing_checkpoint_bytes(root/j['relative_path']))
                               for j, s in zip(remaining, remaining_sizes))
        atomic_writes = sum(sorted((s['full_resume_bytes'] for s in remaining_sizes),
                                   reverse=True)[:len(gpus)])
        required = bytes_to_barrier + atomic_writes + projected['report_allowance_bytes']
        expected = projected['permanent_weights_bytes'][1]/GIB
        upper = projected['permanent_weights_bytes'][2]/GIB
        print(f'Checkpoint retention: {expected:.1f} GiB expected after evaluation '
              f'({upper:.1f} GiB upper bound). Up to {atomic_writes/GIB:.1f} GiB for concurrent writes.', flush=True)
    else:
        required = (8*len(jobs) + 8*len(gpus) + 2)*GIB
    free = shutil.disk_usage(next(path for path in (root, *root.parents) if path.exists())).free
    print(f'Disk preflight: {free/GIB:.1f} GiB free, {required/GIB:.1f} GiB peak additional budget', flush=True)
    if free < required:
        raise RuntimeError('Insufficient filesystem free space for retained checkpoints')
    if any(gpu['total_mib'] < 24*1024 for gpu in gpus.values()):
        raise RuntimeError('Selected device is below the minimum memory profile for baseline configurations')

def production_manifest():
    length_audit = read_json(DATA/'audit/tokenizer-lengths.json')
    for model in ('longformer', 'mmbert'):
        info = length_audit['models'][model]
        if info['summary']['over_cap'] or info['tokenizer_files'] != tokenizer_files(model_path(model)):
            raise ValueError(f'The native full-context length audit does not match local {model}')
    jobs = []
    for protocol in PROTOCOLS:
        for model in MODELS:
            for context in CONTEXTS[model]:
                for seed in SEEDS:
                    config = config_for(model, context, protocol, seed)
                    jobs.append(job_for(config, input_identity(config)))
    manifest = {'schema_version': 2, 'checkpoint_retention': RETENTION_POLICY, 'jobs': jobs}
    validate_experiment_manifest(manifest)
    return manifest


def create_manifest(path, replace_pending=False):
    manifest = production_manifest()
    if path.exists() and read_json(path) != manifest and not replace_pending:
        raise FileExistsError(f'Existing manifest differs: {path}')
    if replace_pending:
        if path != DEFAULT_MANIFEST:
            raise ValueError('Pending replacement is only supported for the canonical production matrix')
        replace_pending_manifest(path, manifest)
    elif not path.exists():
        write_json(path, manifest)
    if path == DEFAULT_MANIFEST:
        ledger = path.parent / '_manifest-status.json'
        if not ledger.exists():
            write_json(ledger, initial_ledger(manifest))
    print(f'{len(manifest["jobs"])} unique CE runs, 48 per protocol: {path}')
    print(f'Manifest identity {fingerprint(manifest)}')
    return manifest


def replace_pending_manifest(path, manifest):
    root = path.parent
    with (root / '_launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = root / '_manifest-status.json'
        old, ledger = read_json(path), read_json(ledger_path)
        old_key, new_key = fingerprint(old), fingerprint(manifest)
        if old_key == new_key == ledger['manifest_sha256']:
            return
        if (any(stage['state'] != 'pending' for run in ledger['runs'].values() for stage in run.values())
                or any((root / protocol).exists() for protocol in PROTOCOLS)
                or (root / 'evaluation-plan.json').exists()):
            raise ValueError('Production has started, so its manifest cannot be replaced')
        archive = root / 'manifest-history' / ledger['manifest_sha256']
        if ledger['manifest_sha256'] == old_key:
            write_json(archive / 'experiment-manifest.json', old)
            write_json(archive / 'status.json', ledger)
        elif old_key != new_key or read_json(archive / 'status.json') != ledger:
            raise ValueError('Unrecognized pending manifest and ledger combination')
        write_json(path, manifest)
        write_json(ledger_path, initial_ledger(manifest))


def placement(jobs, devices, seconds):
    queues = {device: [] for device in devices}
    ongoing = dict.fromkeys(devices, 0.)
    for job in sorted(jobs, key=lambda j: (-seconds(j), j['relative_path'])):
        device = min(devices, key=lambda gpu: (ongoing[gpu], gpu))
        queues[device].append(job)
        ongoing[device] += seconds(job)
    return queues, ongoing

def benchmark_summary(root, destination, minimum_steady_updates=50, worker_results=None):
    reports, retained = {}, []
    training_inputs = {}
    artifact_rates = {}
    for run in sorted(root.glob('*/*/*/*/train-report.json')):
        cfg = read_json(run.parent/'run-config.json')
        c = cfg['job']['config']
        r = read_json(run)
        if not r['fixture'] or not r['completed'] or c['epochs'] != 1:
            continue
        expected = config_for(c['model'], c['context'], c['dataset_protocol'], c['seed'])
        if any(c[k] != value for k, value in expected.items() if k != 'epochs'):
            continue
        row = dict(config=c, report=r, model=read_json(run.parent/'train-environment.json'),
                   environment=cfg['environment'],
                   path=str(run.parent.relative_to(root)))
        key = '/'.join(c[field] for field in ('dataset_protocol', 'model', 'context'))
        training_inputs[key] = cfg['job']['identity']
        if r['history'] and r['history'][0].get('last_bytes') and r.get('reload_seconds') is not None:
            retained.append(row)
        validation = r['history'][0].get('validation_predictions') if r['history'] else None
        if validation:
            key = c['dataset_protocol'], c['model'], c['context']
            rate = validation['bytes'] / r['history'][0]['validation']['support']
            artifact_rates[key] = max(rate, artifact_rates.get(key, 0.))
        if r['benchmark_updates'] and r['history'][0]['steady_updates'] >= minimum_steady_updates:
            by_protocol = reports.setdefault((c['model'], c['context']), {})
            protocol = c['dataset_protocol']
            if protocol not in by_protocol or by_protocol[protocol]['report']['end_utc'] < r['end_utc']:
                by_protocol[protocol] = row
    if not reports:
        raise ValueError(f'No completed benchmark with at least {minimum_steady_updates} steady updates')
    if not retained:
        raise ValueError('A retained smoke checkpoint is needed to measure checkpoint I/O')
    io_rates, checkpoint_sizes = {}, {}
    for row in retained:
        r, model = row['report'], row['config']['model']
        h = r['history'][0]
        index = read_json(root / row['path'] / 'checkpoint-index.json')
        best_bytes = index['criteria']['macro-f1']['size_bytes']
        referenced = h.get('last_reuses_selection', False)
        resume_bytes = h['last_bytes'] + (best_bytes if referenced else 0)
        sizes = checkpoint_sizes.setdefault(model, {'weights_bytes': 0, 'full_resume_bytes': 0})
        sizes['weights_bytes'] = max(sizes['weights_bytes'], best_bytes)
        sizes['full_resume_bytes'] = max(sizes['full_resume_bytes'], resume_bytes)
        io_rates.setdefault(model, []).append({
            'best_write_gibps': best_bytes / GIB / h['selection_save_seconds'],
            'last_write_gibps': h['last_bytes'] / GIB / h['last_save_seconds'],
            'read_gibps': best_bytes / GIB / r['reload_seconds'],
        })
    fallback_rates = [x for values in io_rates.values() for x in values]
    scenarios = {}
    for (model, context), by_protocol in reports.items():
        stats = []
        for row in by_protocol.values():
            r, env, config = row['report'], row['model'], row['config']
            h = r['history'][0]
            docs_per_sec = h['steady_documents']/h['steady_seconds']
            worker_log = root/'matrix-logs'/f'{config["dataset_protocol"]}-{model}-{context}.json'
            worker = (worker_results or {}).get(f'{config["dataset_protocol"]}/{model}/{context}')
            worker_wall = (worker['elapsed_seconds'] if worker else
                           read_json(worker_log)['elapsed_seconds'] if worker_log.exists() else r['duration_seconds'])
            measured_phases = (h['train_seconds'] + h['validation']['seconds'] + h['train_eval']['seconds']
                               + h['selection_save_seconds'] + h.get('last_save_seconds', 0)
                               + (r.get('reload_seconds') or 0))
            setup = max(env['startup_seconds'], worker_wall - measured_phases)
            warmup_overhead = max(0., h['train_seconds'] - h['documents']/docs_per_sec)
            stats.append(dict(protocol=config['dataset_protocol'], manifest_path=row['path'],
                              gpu=row['environment']['gpu'], gpu_uuid=row['environment']['gpu_uuid'],
                              model_class=env['model_class'],
                              batch_size=config['batch_size'], accumulation=config['gradient_accumulation_steps'],
                              gradient_checkpointing=config['gradient_checkpointing'],
                              steady_updates=h['steady_updates'], steady_seconds=h['steady_seconds'],
                              docs_per_sec=docs_per_sec,
                              tokens_per_sec=h['steady_tokens']/h['steady_seconds'],
                              eval_docs_per_sec=h['validation']['documents_per_second'],
                              validation_batch_forward_seconds=h['validation'].get('batch_forward_seconds'),
                              validation_seconds=h['validation']['seconds'],
                              chunks_per_doc=r['coverage']['train']['chunks']/r['coverage']['train']['documents'],
                              startup_seconds=setup + warmup_overhead, worker_wall_seconds=worker_wall,
                              peak_gpu_allocated_bytes=r['peak_gpu_allocated_bytes'], params=env['params']))
        rates = io_rates.get(model, fallback_rates)
        median = lambda name: statistics.median(x[name] for x in stats)
        io_median = lambda name: statistics.median(x[name] for x in rates)
        io_slow = lambda name: min(x[name] for x in rates)
        sizes = checkpoint_sizes.get(model)
        weights = (sizes['weights_bytes'] if sizes else stats[0]['params']*4) / GIB
        full = sizes['full_resume_bytes']/GIB if sizes else 3*weights
        # A selected epoch saves only optimizer state in its resume bundle.
        optimizer_fraction = (full-weights)/full
        scenarios[f'{model}/{context}'] = {
            'measured': stats, 'train_docs_per_sec': median('docs_per_sec'), 'eval_docs_per_sec': median('eval_docs_per_sec'),
            'startup_seconds': median('startup_seconds'), 'best_write_seconds': weights/io_median('best_write_gibps'),
            'last_write_seconds': full/io_median('last_write_gibps'), 'reload_seconds': weights/io_median('read_gibps'),
            'optimizer_fraction': optimizer_fraction,
            'slow_train_docs_per_sec': min(x['docs_per_sec'] for x in stats)*.85,
            'slow_eval_docs_per_sec': min(x['eval_docs_per_sec'] for x in stats)*.85,
            'slow_startup_seconds': max(x['startup_seconds'] for x in stats)*1.15,
            'slow_best_write_seconds': weights/io_slow('best_write_gibps')*1.15,
            'slow_last_write_seconds': full/io_slow('last_write_gibps')*1.15,
            'slow_reload_seconds': weights/io_slow('read_gibps')*1.15,
            'io_source': 'same-model' if model in io_rates else 'parameter-scaled measured checkpoint I/O',
        }
    counts = {p: {k: v['size'] for k, v in read_json(DATA/p/'split-manifest.json')['counts'].items()}
              for p in PROTOCOLS}
    summary = dict(schema_version=2, created_utc=datetime.now(timezone.utc).isoformat(),
                   timings=scenarios, dataset_counts=counts, checkpoint_io=io_rates,
                   checkpoint_sizes=checkpoint_sizes, minimum_steady_updates=minimum_steady_updates)
    scenarios_to_measure = {f'{m}/{c}' for m, contexts in CONTEXTS.items() for c in contexts}
    summary['missing_configurations'] = sorted(scenarios_to_measure - scenarios.keys())
    summary['training_inputs'] = training_inputs
    if not summary['missing_configurations']:
        all_keys = [(p, m, c, seed) for p in PROTOCOLS for m in MODELS for c in CONTEXTS[m] for seed in SEEDS]
        devices = list(range(4))
        budget = {}
        for epochs in (5, 7, 10):
            for slow in (False, True):
                durations = [(estimate(summary, p, m, c, 'train', epochs, slow),
                              estimate(summary, p, m, c, 'evaluate', epochs, slow)) for p, m, c, _ in all_keys]
                # Apply the same longest-first rule independently before and after the freeze barrier.
                makespans = []
                for i in (0, 1):
                    gpu_totals = [0.] * len(devices)
                    for seconds in sorted((d[i] for d in durations), reverse=True):
                        index = min(devices, key=lambda j: (gpu_totals[j], j))
                        gpu_totals[index] += seconds
                    makespans.append(max(gpu_totals))
                budget[f'{epochs}-{"slow" if slow else "central"}'] = {
                    'gpu_hours': sum(sum(d) for d in durations) / 3600,
                    'wall_hours_four_gpu': sum(makespans)/3600,
                    'train_wall_hours': makespans[0]/3600, 'eval_wall_hours': makespans[1]/3600}
        summary['scenarios'] = budget
        if set(checkpoint_sizes) == set(MODELS):
            tasks = [(p, m) for p, m, _, _ in all_keys]
            prediction_sizes = {}
            for protocol, model, context, _ in all_keys:
                key = protocol, model, context
                if key in prediction_sizes or key not in artifact_rates:
                    continue
                count = counts[protocol]
                rate = artifact_rates[key] * 1.25
                prediction_sizes[key] = [
                    math.ceil(rate * (10*count['validation'] + distinct*count['test']))
                    for distinct in (2, 3)]
            prediction_bytes = [sum(prediction_sizes.get((p, m, c), [0, 0])[i] for p, m, c, _ in all_keys)
                                for i in (0, 1)]
            summary['predictions'] = {
                'estimated_bytes': prediction_bytes, 'validation_epochs': 10, 'distinct_test_epochs': [2, 3],
                'sampled_configurations': len(prediction_sizes), 'expected_configurations': 32,
                'basis': 'Observed compact validation bytes per document by protocol/configuration, plus 25% margin',
            }
            summary['storage'] = storage_budget(tasks, len(devices), checkpoint_sizes, prediction_bytes[1])
            weight_bytes = sum(checkpoint_sizes[m]['weights_bytes'] for _, m in tasks)
            summary['bytes_saved_per_matrix_selecting_epoch'] = weight_bytes
            summary['checkpoint_write_savings_bytes'] = {
                str(epochs): [math.ceil(epochs/2)*weight_bytes, epochs*weight_bytes] for epochs in (5, 7, 10)}
    write_json(destination, summary)
    print(f'{len(scenarios)}/16 benchmarked configs, {len(retained)} retained checkpoint measurements: {destination}')
    if 'scenarios' in summary:
        for name, result in summary['scenarios'].items():
            print(f'{name:>10} {result["gpu_hours"]:.2f} GPU-hours, {result["wall_hours_four_gpu"]:.2f} h on four GPUs')
    return summary


def storage_budget(tasks, workers, sizes, prediction_bytes=0):
    """Physical bytes, with a train-all barrier before frozen test evaluation."""
    weight = [sizes[m]['weights_bytes'] for _, m in tasks]
    latest = [sizes[m]['full_resume_bytes'] for _, m in tasks]
    concurrent = sum(sorted(latest, reverse=True)[:workers])
    # One physical snapshot per selected epoch, regardless of alias count.
    permanent = [sum(w*(1 if p == 'original' else distinct) for (p, _), w in zip(tasks, weight))
                 for distinct in (1, 2, 3)]
    # Central planning scenario: two distinct criteria epochs and half of
    # final epochs share their model bytes with a selected snapshot.
    expected_barrier = 2*sum(weight) + sum(latest) - sum(weight)//2
    upper_barrier = 3*sum(weight) + sum(latest)
    reports = 2*GIB + prediction_bytes
    return dict(permanent_weights_bytes=permanent, barrier_expected_bytes=expected_barrier,
                barrier_upper_bytes=upper_barrier, concurrent_write_bytes=concurrent,
                peak_expected_bytes=expected_barrier+concurrent+reports,
                peak_upper_bytes=upper_barrier+concurrent+reports, report_allowance_bytes=reports)


def estimate(summary, protocol, model, context, phase, epochs=10, slow=False):
    if summary is None or f'{model}/{context}' not in summary['timings']:
        return None
    data = summary['dataset_counts'][protocol]
    row = summary['timings'][f'{model}/{context}']
    key = lambda name: row[f'slow_{name}' if slow else name]
    if phase == 'train':
        selected_epochs = epochs if slow else math.ceil(epochs/2)
        checkpoint_time = (epochs*key('last_write_seconds')
                           + selected_epochs*(key('best_write_seconds')
                                              - (1-row['optimizer_fraction'])*key('last_write_seconds')))
        return key('startup_seconds') + epochs * (
            data['train']/key('train_docs_per_sec') + (data['validation']+128)/key('eval_docs_per_sec')) + checkpoint_time
    tracks = 3 if slow else 2
    # Budget one extra checkpoint-read interval for checksum verification.
    return key('startup_seconds') + tracks*(data['test']/key('eval_docs_per_sec') + 2*key('reload_seconds'))

# 11. Single-run command line

def worker_arguments(parser):
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--run-id')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--strategy', '--context', dest='context',
                        choices=('truncated', *STRATEGIES, 'full-context'))
    parser.add_argument('--protocol', '--dataset-protocol', dest='dataset_protocol', choices=PROTOCOLS)
    parser.add_argument('--phase', choices=('train', 'evaluate'), default='train')
    parser.add_argument('--evaluation-plan', type=Path)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--aggregation', choices=BUNDLES)
    parser.add_argument('--head', dest='head_type', choices=('categorical-linear', 'ordinal-monotone'))
    parser.add_argument('--loss', choices=('ce', 'ordinal-bce'))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--gradient-accumulation-steps', type=int)
    parser.add_argument('--max-length', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--validation-fraction', type=float)
    parser.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output-root', type=Path)


def worker_job(args):
    overrides = ('epochs', 'patience', 'batch_size', 'gradient_accumulation_steps', 'max_length',
                 'learning_rate', 'validation_fraction', 'gradient_checkpointing', 'precision')
    if (args.manifest is None) != (args.run_id is None):
        raise ValueError('Supply --manifest and --run-id together')
    if args.phase == 'evaluate' and (args.manifest is None or args.evaluation_plan is None):
        raise ValueError('Evaluation requires the frozen experiment manifest and evaluation plan')
    if args.manifest:
        manifest = open_manifest(args.manifest)
        job = next((row for row in manifest['jobs'] if row['run_id'] == args.run_id), None)
        if job is None:
            raise ValueError(f'Unknown run ID: {args.run_id}')
        c = job['config']
        for field in ('model', 'context', 'dataset_protocol', 'seed', 'aggregation', 'head_type', 'loss', *overrides):
            value = getattr(args, field)
            if value is not None and value != c[field]:
                raise ValueError(f'{field} differs from the frozen manifest row')
        root = args.manifest.resolve().parent
        if args.output_root and args.output_root.resolve() != root:
            raise ValueError('A manifest-bound worker writes alongside its manifest')
        if args.evaluation_plan and args.evaluation_plan.resolve() != control_directory(root, manifest)/'evaluation-plan.json':
            raise ValueError('The evaluation plan must belong to this manifest’s output root')
        if historical_job(job, manifest):
            raise RuntimeError('Historical jobs are read-only and can only be verified or skipped')
        actual = input_identity(c, include_test=False)
        if any(job['identity'].get(k) != v for k, v in actual.items()):
            raise ValueError('Current dataset/model/code differs from manifest')
        return job, root

    if args.model is None:
        raise ValueError('Choose --model or a frozen manifest row')
    c = config_for(args.model, args.context or 'truncated', args.dataset_protocol or 'clean', args.seed or SEEDS[0],
                   aggregation=args.aggregation or 'mean-logits')
    if any(getattr(args, field) not in (None, c[field]) for field in ('head_type', 'loss')):
        raise ValueError('Head and loss must match the declared aggregation bundle')
    for key in overrides:
        value = getattr(args, key)
        if value is not None:
            c[key] = value
    if c['max_length'] != (512 if c['context'] in STRATEGIES else context_cap(c['model'], c['context'])):
        raise ValueError('Context token cap is frozen')
    if min(c['epochs'], c['patience'], c['batch_size'], c['gradient_accumulation_steps']) < 1:
        raise ValueError('Expected positive epoch, patience and batch settings')
    root = (args.output_root or ROOT/'outputs/baseline-single').resolve()
    if root == BASELINE or root.is_relative_to(BASELINE):
        raise ValueError('Use the production manifest to write inside the production output root')
    return job_for(c, input_identity(c, include_test=False)), root


def worker(args):
    start = timestamp(), time.monotonic()
    job, root = worker_job(args)
    c = job['config']
    roles = (open_manifest(args.manifest)['partition_design'][c['partition']]
             if 'partition' in c else None)
    fixture = c.get('smoke_fixture')
    if args.dry_run:
        print(json.dumps({'job': job, 'output_root': str(root), 'phase': args.phase, 'resume': args.resume}, indent=2))
        return
    load_training_dependencies()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Run inside an allocated Slurm GPU task')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Worker requires exactly one GPU visible through CUDA_VISIBLE_DEVICES')
    gpu_uuid = cuda_uuid(torch, 0)
    assigned = os.environ.get('SENSDOC_GPU_UUID')
    if assigned and assigned != gpu_uuid:
        raise RuntimeError(f'CUDA resolved {gpu_uuid} instead of the assigned GPU {assigned}')
    seed_all(c['seed'])
    out = root / job['relative_path']
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[c['precision']]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This GPU does not support requested bfloat16')
    with run_lock(out):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                            handlers=[logging.StreamHandler(), logging.FileHandler(out/'progress.log')])
        run_path = out/'run-config.json'
        report_path = out/('train-report.json' if args.phase == 'train' else 'test-report.json')
        if run_path.exists():
            if read_json(run_path)['job'] != job:
                raise FileExistsError(f'Existing directory belongs to another configuration: {out}')
            if report_path.exists():
                if not args.resume:
                    raise FileExistsError(f'Completed {args.phase} exists: {out}')
                if args.phase == 'evaluate':
                    plan = read_json(args.evaluation_plan)
                    verify_evaluation_freeze(root, plan, job, args.manifest)
                    prune_completed(out, job, plan)
                else:
                    completed(root, job, 'train')
                LOG.info('Verified completed stage remains intact: %s', out)
                return
            if args.phase == 'train' and not args.resume:
                raise FileExistsError(f'Run already exists. Use --resume: {out}')
        elif args.phase == 'evaluate':
            raise FileNotFoundError('Training must complete before evaluation')
        else:
            environment = dict(
                python=sys.version.split()[0], torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                gpu_uuid=gpu_uuid,
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
            write_json(run_path, dict(schema_version=1, job=job, environment=environment, created_utc=start[0]))
        write_json(out/'current-progress.json', dict(stage='loading', phase=args.phase, time_utc=timestamp()))
        torch.cuda.reset_peak_memory_stats()
        tokenizer = load_tokenizer(c['model'])
        ref = tokenizer if c['model'] == 'bert' else load_tokenizer('bert')
        if args.phase == 'train':
            if roles is None:
                fit, val = training_partitions(c, job['identity'])
            else:
                _, by_id = source_partition(c, job['identity'], 'train')
                fit, val = ([by_id[i] for i in roles[role]] for role in ('fit', 'checkpoint_validation'))
            if fixture and roles is None:
                fit, val, _ = fixture_partitions(c, fit, val)
            train_eval = sample(fit, 32 if fixture else c['train_eval_size'], 42)
            datasets = tuple(EncodedDataset(rows, tokenizer, ref, c) for rows in (fit, val, train_eval))
        else:
            if not (out/'train-report.json').is_file():
                raise FileNotFoundError('Training is incomplete')
            plan = read_json(args.evaluation_plan)
            intended = plan['runs'].get(job['run_id'])
            if intended is None or intended['key'] != job['key'] or intended['index_sha256'] != file_sha(out/'checkpoint-index.json'):
                raise ValueError('Test access requires a matching frozen checkpoint index')
            verify_evaluation_freeze(root, plan, job, args.manifest)
            if plan['schema_version'] == 3:
                marker = out/'frozen-evaluation.json'
                local = {key: plan[key] for key in ('schema_version', 'primary', 'tracks')}
                local['runs'] = {job['run_id']: intended}
                if marker.is_file() and read_json(marker) != local:
                    raise ValueError('Run evaluation checkpoint provenance changed')
                if not marker.is_file():
                    write_json(marker, local)
            if roles is not None:
                test = {}
                for role in roles:
                    if role in ('fit', 'checkpoint_validation'):
                        continue
                    _, by_id = source_partition(c, job['identity'], 'test' if role == 'test-transfer' else 'train')
                    test[role] = EncodedDataset([by_id[i] for i in roles[role]], tokenizer, ref, c)
            elif fixture:
                fit, val = training_partitions(c, job['identity'])
                _, _, evaluation_rows = fixture_partitions(c, fit, val)
            else:
                split, by_id = source_partition(c, job['identity'], 'test')
                evaluation_rows = [by_id[i] for i in split['partition_ids']['test']]
            if roles is None:
                test = EncodedDataset(evaluation_rows, tokenizer, ref, c)
        LOG.info('loading local model %s on %s', c['model'], torch.cuda.get_device_name())
        model = configure_head(load_model(c['model']), c).cuda()
        if c['gradient_checkpointing']:
            if not model.supports_gradient_checkpointing:
                raise ValueError(f'{c["model"]} does not support requested gradient checkpointing')
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        window = max(model.config.attention_window) if c['model'] == 'longformer' else None
        collator = Collator(tokenizer, window)
        metadata = dict(
            config_model_type=model.config.model_type, model_class=type(model).__name__,
            model_positions=model.config.max_position_embeddings, tokenizer_class=type(tokenizer).__name__,
            special_ids=tokenizer.all_special_ids, tokenizer_max_length=tokenizer.model_max_length,
            params=sum(p.numel() for p in model.parameters()),
            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            attention_window=window, startup_seconds=time.monotonic()-start[1],
            pad_token_id=tokenizer.pad_token_id, global_first_token=window is not None, gpu_uuid=gpu_uuid)
        write_json(out/f'{args.phase}-environment.json', metadata)
        if args.phase == 'train':
            report = train(model, job, out, datasets, collator, dtype, bool(fixture),
                           fixture['benchmark_updates'] if fixture else 0, args.resume, start)
        else:
            report = frozen_evaluate(model, job, out, test, collator, dtype, start, plan)
            prune_completed(out, job, plan)
        write_json(out/'current-progress.json', dict(stage='complete', phase=args.phase, time_utc=timestamp()))
        LOG.info('%s complete in %.2fs; peak allocation %.2f GiB', args.phase, report['duration_seconds'],
                 report['peak_gpu_allocated_bytes']/2**30)

# 12. Manifest-bound queue preparation and artifact verification

def config_key(config):
    return tuple(config[key] for key in ('dataset_protocol', 'model', 'context', 'seed'))


def historical_job(job, manifest):
    return manifest['schema_version'] == 3 and 'experiment_family' not in job['config']


def control_directory(root, manifest):
    return root/'.catalogues'/fingerprint(manifest) if manifest['schema_version'] == 3 else root


def catalogue_options_match(group, cfg, args):
    return (matches(cfg, args, tuple(comma_indices(args.seeds, SEEDS)) if args.seeds else SEEDS)
            and (not args.group or group in args.group)
            and args.aggregation in ('all', cfg['aggregation']))


def fixed_catalogue(args, *, fixture=False):
    """Generate an exact selected manifest without superseding baseline science."""
    jobs, history = [], None
    if not fixture:
        history, mapping = historical_catalogue(BASELINE)
        if read_json(BASELINE/'manifest-history/canonical-baseline-v1.json') != mapping:
            raise ValueError('Apply and verify the historical migration before launching a cumulative suite')
        verified_historical_paths(BASELINE, mapping)
        jobs.extend(job for job in history['jobs'] if catalogue_options_match('A', job['config'], args))
    for group, model, context, aggregation in catalogue(args.suite):
        if group == 'A' and not fixture:
            continue
        protocols = PROTOCOLS if group == 'A' else ('clean',)
        for protocol in protocols:
            for seed in ((SEEDS[0],) if fixture else SEEDS):
                cfg = config_for(model, context, protocol, seed, aggregation=aggregation,
                                 family='fixed-fixture' if fixture else 'fixed-extension')
                if not catalogue_options_match(group, cfg, args):
                    continue
                known = input_identity(cfg, include_test=not fixture)
                if fixture:
                    cfg = fixture_config(cfg, *training_partitions(cfg, known),
                                         args.benchmark_updates, args.smoke_epochs)
                jobs.append(job_for(cfg, known))
    return dict(schema_version=3, experiment_family='fixed-fixture' if fixture else 'fixed-cumulative',
                fixture=fixture, checkpoint_retention=RETENTION_POLICY, suite=args.suite,
                historical_manifest_sha256=fingerprint(history) if history else None, jobs=jobs)


def require_fixed_catalogue(suite):
    """Prove the declared prerequisite without consulting fixed-split scores."""
    selector = argparse.Namespace(suite=suite, protocol='both', model='all', strategy='all',
                                  aggregation='all', seeds=None, group=None)
    expected = fixed_catalogue(selector)
    required = {job['run_id']: job['key'] for job in expected['jobs']}
    if suite == 'baseline':
        probes = [read_json(DEFAULT_MANIFEST)]
    else:
        probes = [read_json(path) for path in BASELINE.glob('encoder-catalogue-*.json')]
    for candidate in probes:
        found = {job['run_id']: job['key'] for job in candidate['jobs']}
        if any(found.get(key) != value for key, value in required.items()):
            continue
        _, ledger = ledger_at(BASELINE, candidate)
        if all(all(ledger['runs'][run_id][phase]['state'] == 'complete' for phase in ('train', 'evaluate'))
               for run_id in required):
            return len(required)
    raise RuntimeError(f'Complete the fixed {suite} suite before the OOF stage ({len(required)} required runs).')


def verify_oof_roles(design, *, fixture):
    source = read_json(DATA/'clean/split-manifest.json')
    expected_parts = ('fold-0', 'fold-1', 'fold-2', 'refit')
    if set(design) != set(expected_parts):
        raise ValueError('Three outer folds and one assessment refit are required')
    supplied_test = set(source['partition_ids']['test'])
    development = set(source['partition_ids']['train']+source['partition_ids']['validation'])
    family = {doc_id: row['group_id'] for doc_id, row in source['documents'].items()}
    assess = set(design['refit']['assessment'])
    oof = [doc_id for part in expected_parts[:-1] for doc_id in design[part]['oof']]
    dev = set(oof)
    if (len(dev) != len(oof) or (dev | assess) - development or dev & assess
            or {family[i] for i in dev} & {family[i] for i in assess | supplied_test}
            or {family[i] for i in assess} & {family[i] for i in supplied_test}):
        raise ValueError('OOF coverage or held-out group separation differs')
    if not fixture and (len(dev) != 2528 or len(assess) != 633 or dev | assess != development):
        raise ValueError('The approved exact OOF and assessment sizes are required')
    for part in expected_parts:
        roles = design[part]
        prediction = {'oof'} if part != 'refit' else {'assessment'} if fixture else {'assessment', 'test-transfer'}
        if set(roles) != {'fit', 'checkpoint_validation'} | prediction:
            raise ValueError('Unexpected prediction role')
        groups = [{family[i] for i in ids} for ids in roles.values()]
        expected = (development - assess if fixture else dev) - set(roles.get('oof', ()))
        fit, checkpoint = set(roles['fit']), set(roles['checkpoint_validation'])
        if (len(set.union(*groups)) != sum(map(len, groups)) or (fit | checkpoint) - expected
                or not fixture and fit | checkpoint != expected or
                any(not ids or len(ids) != len(set(ids)) for ids in roles.values())):
            raise ValueError(f'Fitting, checkpoint validation and held-out families overlap or are incomplete in {part}')
        if part == 'refit' and not fixture and set(roles['test-transfer']) != supplied_test:
            raise ValueError('Refit must predict the supplied test set')


def oof_catalogue(args):
    path = args.oof
    design = read_json(path)
    if (args.protocol != 'clean' or args.seeds and args.seeds != str(SEEDS[0])
            or design['schema_version'] != 2 or design['seed'] != SEEDS[0]
            or design['historical_split_sha256'] != file_sha(DATA/'clean/split-manifest.json')):
        raise ValueError('OOF requires the frozen clean design, protocol clean and one fixed seed')
    frozen = design['roles']
    verify_oof_roles(frozen, fixture=False)
    if args.smoke:
        source = read_json(DATA/'clean/split-manifest.json')
        docs = source['documents']
        def reduced(ids, n):
            return [doc_id for label in LABELS for doc_id in [i for i in ids if docs[i]['label'] == label][:n]]
        # Reduce each independently audited role. Fixture fits still exclude the full held-out fold.
        predict = {f'fold-{i}': reduced(frozen[f'fold-{i}']['oof'], 4) for i in range(3)}
        frozen = {part: {
            'fit': reduced(frozen[part]['fit'], 4),
            'checkpoint_validation': reduced(frozen[part]['checkpoint_validation'], 2),
            'oof': ids,
        } for part, ids in predict.items()} | {'refit': {
            'fit': reduced(frozen['refit']['fit'], 4),
            'checkpoint_validation': reduced(frozen['refit']['checkpoint_validation'], 2),
            'assessment': reduced(frozen['refit']['assessment'], 4),
        }}
    jobs = []
    for group, model, context, aggregation in catalogue(args.suite):
        c = config_for(model, context, 'clean', SEEDS[0], aggregation=aggregation, family='oof-encoder')
        if not catalogue_options_match(group, c, args):
            continue
        inputs = input_identity(c, include_test=not args.smoke)
        for part, partition in frozen.items():
            cfg = {**c, 'partition': part}
            if args.smoke:
                target = 'assessment' if part == 'refit' else 'oof'
                cfg.update(epochs=args.smoke_epochs, smoke_fixture={
                    'benchmark_updates': 0, 'fit_ids': partition['fit'],
                    'validation_ids': partition['checkpoint_validation'], 'evaluation_ids': partition[target]})
            roles_digest = {role: fingerprint(ids) for role, ids in partition.items() if role not in ('fit', 'checkpoint_validation')}
            jobs.append(job_for(cfg, {**inputs, 'partition_design_sha256': file_sha(path),
                                      'partition_roles_sha256': fingerprint(partition), 'prediction_ids_sha256': roles_digest}))
    return dict(schema_version=3, experiment_family='oof-encoder', fixture=args.smoke, suite=args.suite,
                checkpoint_retention=RETENTION_POLICY, partition_design=frozen, partition_source=str(path.resolve()),
                partition_source_sha256=file_sha(path), jobs=jobs)


def validate_experiment_manifest(manifest):
    if manifest['schema_version'] == 3:
        jobs = manifest['jobs']
        if (not jobs or len({job['run_id'] for job in jobs}) != len(jobs)
                or len({job['relative_path'] for job in jobs}) != len(jobs)
                or manifest['checkpoint_retention'] != RETENTION_POLICY):
            raise ValueError('Expected unique nonempty catalogue jobs and the declared retention policy')
        if manifest['experiment_family'] == 'oof-encoder':
            path = Path(manifest['partition_source'])
            if file_sha(path) != manifest['partition_source_sha256']:
                raise ValueError('OOF split design changed')
            declared = read_json(path)['roles']
            design = manifest['partition_design']
            verify_oof_roles(design, fixture=manifest['fixture'])
            if (not manifest['fixture'] and design != declared
                    or any(set(ids) - set(declared[part][role]) for part, roles in design.items()
                           for role, ids in roles.items())):
                raise ValueError('OOF roles differ from the frozen source design')
        for job in jobs:
            c = job['config']
            if job != job_for(c, job['identity']):
                raise ValueError('Catalogue entry does not reproduce its recorded identity')
            expected = config_for(c['model'], c['context'], c['dataset_protocol'], c['seed'],
                                  aggregation=c['aggregation'], family=c.get('experiment_family'))
            if manifest['fixture']:
                fixture = c['smoke_fixture']
                ids = [fixture[f] for f in ('fit_ids', 'validation_ids', 'evaluation_ids')]
                if (c['epochs'] not in (1, 2) or any(not v for v in ids)
                        or len(set().union(*ids)) != sum(map(len, ids))):
                    raise ValueError('Invalid extended smoke fixture')
                expected.update(epochs=c['epochs'], smoke_fixture=fixture)
            if 'partition' in c:
                if c['partition'] not in ('fold-0', 'fold-1', 'fold-2', 'refit') or c['dataset_protocol'] != 'clean':
                    raise ValueError('Invalid OOF configuration')
                expected['partition'] = c['partition']
                roles = manifest['partition_design'][c['partition']]
                known = job['identity']
                if (known['partition_design_sha256'] != manifest['partition_source_sha256']
                        or known['partition_roles_sha256'] != fingerprint(roles)
                        or known['prediction_ids_sha256'] != {
                            role: fingerprint(ids) for role, ids in roles.items()
                            if role not in ('fit', 'checkpoint_validation')}):
                    raise ValueError('Worker identity differs from its frozen fold roles')
            if (c != expected or ('test_sha256' in job['identity']) != (not manifest['fixture'])
                    or not job['identity'].get('code_sha256')):
                raise ValueError('Catalogue configuration differs from its declared bundle or roles')
        return
    scope = manifest.get('fixture_scope')
    if scope is None:
        validate_manifest(manifest)
    else:
        expected = {tuple(key) for key in scope}
        jobs = manifest['jobs']
        if (not jobs or len(expected) != len(scope) or len(jobs) != len(expected)
                or {config_key(j['config']) for j in jobs} != expected
                or len({j['run_id'] for j in jobs}) != len(jobs)
                or manifest['schema_version'] != 2 or manifest['checkpoint_retention'] != RETENTION_POLICY):
            raise ValueError('Smoke jobs must match the complete fixture scope')
    for job in manifest['jobs']:
        c = job['config']
        protocol, model, context, seed = config_key(c)
        expected = config_for(model, context, protocol, seed)
        if scope is not None:
            fixture = c['smoke_fixture']
            has_test = 'test_sha256' in job['identity']
            if (seed != SEEDS[0] or protocol not in PROTOCOLS or has_test or job_for(c, job['identity']) != job
                    or type(c['epochs']) is not int or c['epochs'] not in (1, 2)
                    or type(fixture['benchmark_updates']) is not int or fixture['benchmark_updates'] < 0):
                raise ValueError('Invalid training-derived fixture identity')
            ids = [fixture[field] for field in ('fit_ids', 'validation_ids', 'evaluation_ids')]
            if any(not items for items in ids) or len(set().union(*ids)) != sum(map(len, ids)):
                raise ValueError('A fixture has empty or overlapping partitions')
            expected.update(epochs=c['epochs'], smoke_fixture=fixture)
        elif 'test_sha256' not in job['identity']:
            raise ValueError('A production entry requires a test fingerprint')
        if c != expected:
            raise ValueError(f'Run differs from the frozen baseline configuration: {config_key(c)}')


def open_manifest(path):
    path = path.resolve()
    manifest = read_json(path)
    validate_experiment_manifest(manifest)
    if ('fixture_scope' in manifest or manifest.get('fixture')) and path.parent.is_relative_to(BASELINE):
        raise ValueError('Smoke fixtures require isolated outputs')
    return manifest


def completed(root, job, phase, plan=None):
    out = root/job['relative_path']
    report_path = out/('train-report.json' if phase == 'train' else 'test-report.json')
    if not report_path.is_file():
        return False
    report = read_json(out/'train-report.json')
    if report.get('fixture', False) != ('smoke_fixture' in job['config']):
        raise ValueError(f'Training fixture identity differs: {out}')
    index = training_artifacts(out, job)
    if phase == 'evaluate' or (out/RETENTION).exists():
        if 'experiment_family' not in job['config']:
            plan = read_json(root/'evaluation-plan.json') if plan is None or plan['schema_version'] == 3 else plan
        elif plan is None or job['run_id'] not in plan['runs']:
            plan = read_json(out/'frozen-evaluation.json')
    state = verified_retention(out, job, index, plan)
    verify_weight_links(out, index, removable=state['intent']['remove'] if state else ())
    last = out/LAST_STATE
    if state is None and (not last.is_file() or last.is_symlink()):
        raise ValueError(f'Missing resumable epoch state: {out}')
    if state and state['state'] == 'complete':
        if any((out/name).exists() or (out/name).is_symlink() for name in state['intent']['remove']):
            raise ValueError(f'Checkpoint retention targets reappeared: {out}')
        return True
    if phase == 'evaluate':
        evaluation_artifacts(out, job, index, plan)
        return False  # The worker can finish interrupted retention without reloading the model.
    return True


def freeze(root, jobs, manifest):
    if manifest.get('schema_version') == 3:
        return freeze_catalogue(root, manifest)
    protocols = {job['config']['dataset_protocol'] for job in jobs}
    required = {p: [j for j in manifest['jobs'] if j['config']['dataset_protocol'] == p]
                for p in PROTOCOLS if p in protocols}
    for protocol, cohort in required.items():
        missing = [j['run_id'] for j in cohort if not completed(root, j, 'train')]
        if missing:
            raise RuntimeError(f'{protocol} requires all {len(cohort)} training runs before freeze '
                               f'({len(missing)} still incomplete)')
    fixture = manifest if 'fixture_scope' in manifest else None
    selections = {p: freeze_selection(root, p, cohort, fixture_manifest=fixture) for p, cohort in required.items()}
    policy = {'schema_version': 2, 'primary': {'criterion': 'macro-f1', 'rule': 'argmax', 'calibration': 'uncalibrated'},
              'tracks': list(CHECKPOINTS)}
    if fixture:
        policy['fixture_manifest_sha256'] = fingerprint(manifest)
    registry_path = root/'evaluation-plan.json'
    registry = read_json(registry_path) if registry_path.exists() else {
        **policy, 'runs': {}, 'validation_selections': {}}
    if any(registry.get(key) != value for key, value in policy.items()):
        raise ValueError('Existing evaluation policy differs from the baseline')
    for protocol, entry in selections.items():
        if registry['validation_selections'].setdefault(protocol, entry) != entry:
            raise ValueError(f'Configuration selection changed after freeze: {protocol}')
    for cohort in required.values():
        for job in cohort:
            entry = {'key': job['key'], 'index_sha256': file_sha(root/job['relative_path']/'checkpoint-index.json')}
            if registry['runs'].setdefault(job['run_id'], entry) != entry:
                raise ValueError(f'Checkpoint selection changed after freeze: {job["run_id"]}')
    if not registry_path.exists() or read_json(registry_path) != registry:
        write_json(registry_path, registry)


def freeze_catalogue(root, manifest):
    entries = {}
    for job in manifest['jobs']:
        if not completed(root, job, 'train'):
            raise RuntimeError(f'Complete the selected training cohort before evaluation; pending {job["run_id"]}')
        if historical_job(job, manifest):
            continue
        out = root/job['relative_path']
        index = training_artifacts(out, job)
        config = job['config']
        ids = (config['smoke_fixture']['validation_ids'] if manifest['fixture'] else
               manifest['partition_design'][config['partition']]['checkpoint_validation'] if 'partition' in config else
               read_json(DATA/config['dataset_protocol']/'split-manifest.json')['partition_ids']['validation'])
        for item in index['criteria'].values():
            path = out/item['predictions']
            verified_prediction(path, {'file': path.name, 'sha256': item['predictions_sha256']}, ids=ids,
                                role='validation', key=job['key'], epoch=item['epoch'], weights=item['weights_sha256'])
        entries[job['run_id']] = {'key': job['key'], 'index_sha256': file_sha(out/'checkpoint-index.json')}
    plan = dict(schema_version=3, primary={'criterion': 'macro-f1', 'rule': 'argmax', 'calibration': 'uncalibrated'},
                tracks=list(CHECKPOINTS), manifest_sha256=fingerprint(manifest), runs=entries)
    path = control_directory(root, manifest)/'evaluation-plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Frozen catalogue selections changed')
    if not path.exists():
        write_json(path, plan)


def verify_evaluation_freeze(root, plan, job, manifest_path):
    manifest = open_manifest(manifest_path)
    if manifest['schema_version'] == 3:
        expected = {entry['run_id']: entry['key'] for entry in manifest['jobs'] if not historical_job(entry, manifest)}
        if (plan['schema_version'] != 3 or plan.get('manifest_sha256') != fingerprint(manifest)
                or {run_id: item['key'] for run_id, item in plan['runs'].items()} != expected):
            raise ValueError('Evaluation requires the complete, selected catalogue freeze')
        return
    fixture_key = fingerprint(manifest) if 'fixture_scope' in manifest else None
    if plan['schema_version'] != 2 or plan.get('fixture_manifest_sha256') != fixture_key:
        raise ValueError('Evaluation plan belongs to a different experiment')
    verify_frozen_selection(root, plan, job)
    protocol = job['config']['dataset_protocol']
    selection = read_json(root/plan['validation_selections'][protocol]['file'])
    cohort = {j['run_id']: j['key'] for j in manifest['jobs'] if j['config']['dataset_protocol'] == protocol}
    if ({entry['run_id']: entry['key'] for entry in selection['per_run']} != cohort
            or len(selection['per_run']) != len(cohort)
            or any(plan['runs'].get(run_id, {}).get('key') != key for run_id, key in cohort.items())):
        raise ValueError('Evaluation requires the full frozen validation cohort')


def comma_indices(raw, choices=None):
    values = tuple(int(value) for value in raw.split(','))
    if len(set(values)) != len(values) or min(values) < 0 or choices is not None and not set(values) <= set(choices):
        raise ValueError(f'Expected unique supported indices: {raw!r}')
    return values


def matches(config, args, seeds):
    return (args.protocol in ('both', config['dataset_protocol']) and args.model in ('all', config['model'])
            and args.strategy in ('all', config['context']) and config['seed'] in seeds)


def smoke_manifest(args):
    global np
    import numpy as np

    jobs = []
    for protocol in PROTOCOLS:
        pools = {}
        for model, contexts in CONTEXTS.items():
            for context in contexts:
                config = config_for(model, context, protocol, SEEDS[0])
                if not matches(config, args, (SEEDS[0],)):
                    continue
                inputs = input_identity(config, include_test=False)
                representation = context if context in STRATEGIES else 'complete'
                if representation not in pools:
                    pools[representation] = training_partitions(config, inputs)
                updates = args.benchmark_updates if protocol == 'original' else 0
                cfg = fixture_config(config, *pools[representation], updates, args.smoke_epochs)
                jobs.append(job_for(cfg, inputs))
    manifest = {'schema_version': 2, 'checkpoint_retention': RETENTION_POLICY,
                'fixture_scope': [list(config_key(j['config'])) for j in jobs], 'jobs': jobs}
    validate_experiment_manifest(manifest)
    return manifest


def ledger_at(root, manifest):
    path = control_directory(root, manifest)/'_manifest-status.json'
    ledger = read_json(path) if path.exists() else initial_ledger(manifest)
    if (ledger['manifest_sha256'] != fingerprint(manifest)
            or set(ledger['runs']) != {j['run_id'] for j in manifest['jobs']}):
        raise ValueError('Another manifest owns the experiment status ledger')
    return path, ledger


def prepare_launch(args):
    indices = comma_indices(args.gpus)
    if args.retry_failed and not args.resume:
        raise ValueError('--retry-failed requires --resume')
    if args.manifest and (args.oof or args.suite or args.group or args.aggregation != 'all' or args.smoke):
        raise ValueError('Use either a prepared manifest or catalogue selectors')
    if args.benchmark_updates < 0:
        raise ValueError('Benchmark updates must be nonnegative')
    if args.smoke and args.suite is None and not args.group and args.aggregation == 'all' and not args.oof:
        if args.seeds or args.manifest or args.benchmark_updates < 0:
            raise ValueError('Smoke uses seed 1729 and a training-derived manifest')
        manifest = smoke_manifest(args)
        smoke_root = args.smoke_root.resolve()
        if not smoke_root.is_relative_to(SMOKE):
            raise ValueError(f'Smoke output must be under {SMOKE}')
        root = smoke_root/'runs'/fingerprint(manifest)
        manifest_path = root/DEFAULT_MANIFEST.name
        jobs = manifest['jobs']
    elif args.manifest:
        manifest_path = args.manifest.resolve()
        manifest = open_manifest(manifest_path)
        if 'fixture_scope' in manifest:
            raise ValueError('Use --smoke to launch a fixture cohort')
        root = manifest_path.parent
        seeds = comma_indices(args.seeds, SEEDS) if args.seeds else SEEDS
        jobs = [job for job in manifest['jobs'] if matches(job['config'], args, seeds)]
    else:
        args.suite = args.suite or ('baseline' if args.smoke else 'core')
        if args.group and not set(args.group) <= set(GROUPS[args.suite]):
            raise ValueError('Selected groups are outside the suite; hierarchy requires --suite full')
        manifest = oof_catalogue(args) if args.oof else fixed_catalogue(args, fixture=args.smoke)
        validate_experiment_manifest(manifest)
        if args.smoke:
            smoke_root = args.smoke_root.resolve()
            if not smoke_root.is_relative_to(SMOKE):
                raise ValueError(f'Smoke output must be under {SMOKE}')
            root = smoke_root/'runs'/fingerprint(manifest)
        else:
            root = args.oof.resolve().parent if args.oof else BASELINE
        manifest_path = root/f'encoder-catalogue-{fingerprint(manifest)[:20]}.json'
        jobs = manifest['jobs']
    if not jobs:
        raise ValueError('No supported model, strategy, protocol and seed combination selected')
    if manifest.get('experiment_family') == 'oof-encoder' and not manifest['fixture'] and not args.dry_run:
        count = require_fixed_catalogue(manifest['suite'])
        print(f'Fixed-split prerequisite complete: {count} verified entries.')
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f'Existing experiment manifest differs: {manifest_path}')
    ledger_at(root, manifest)
    gpus = allocated_gpus(indices, allow_busy=args.dry_run)
    extended = manifest['schema_version'] == 3
    baseline_benchmark = read_json(args.benchmark_summary) if not extended and args.benchmark_summary.is_file() else None
    phases = ('train', 'evaluate') if args.phase == 'all' else (args.phase,)
    preflight(root, [j for j in jobs if not historical_job(j, manifest)], gpus, baseline_benchmark, phases,
              fixture=args.smoke)
    summary = baseline_benchmark
    if summary and any(row.get('code_sha256') != jobs[0]['identity']['code_sha256']
                       for row in summary['training_inputs'].values()):
        print('ETA uses prior encoder measurements with matching data and model inputs.')
    launch = dict(manifest=manifest, manifest_path=str(manifest_path), root=str(root),
                  fixture=args.smoke, dry_run=args.dry_run, resume=args.resume, retry_failed=args.retry_failed,
                  summary=summary, phases=phases, gpus=gpus, selected=[j['run_id'] for j in jobs])
    write_json(args.session/'launch.json', launch)
    (args.session/'root').write_text(f'{root}\n')
    (args.session/'manifest').write_text(f'{manifest_path}\n')
    control = control_directory(root, manifest)
    (args.session/'evaluation-plan').write_text(f'{control / "evaluation-plan.json"}\n')
    with (args.session/'gpus.tsv').open('w') as stream:
        for index, gpu in gpus.items():
            print(index, gpu['gpu_uuid'], sep='\t', file=stream)
            print(f'GPU {index} | physical {gpu["physical_index"]} | {gpu["gpu_uuid"]} '
                  f'| {gpu["gpu"]} | {gpu["used_mib"]}/{gpu["total_mib"]} MiB in use'
                  f'{" | BUSY (hypothetical placement)" if gpu["busy"] else ""}')
    print(f'{len(jobs)} configurations | phases {", ".join(phases)} | manifest {fingerprint(manifest)}')
    if extended:
        historical = sum(historical_job(j, manifest) for j in jobs)
        count = Counter(j['config']['aggregation'] for j in jobs)
        print(f'{historical} immutable historical entries, {len(jobs)-historical} extension entries | {dict(count)}')
    return 0


def activate_launch(root, launch):
    manifest = launch['manifest']
    manifest_path = Path(launch['manifest_path'])
    path, ledger = ledger_at(root, manifest)
    if not manifest_path.exists() and (launch['fixture'] or manifest['schema_version'] == 3):
        write_json(manifest_path, manifest)
    if read_json(manifest_path) != manifest:
        raise ValueError('Experiment manifest changed after preflight')
    if not path.exists():
        write_json(path, ledger)


def queue_phase(session, root, launch, ledger, phase):
    jobs = selected_jobs(launch)
    plan_path = control_directory(root, launch['manifest'])/'evaluation-plan.json'
    plan = read_json(plan_path) if phase == 'evaluate' and plan_path.exists() else None
    pending, blocked = [], False
    for job in jobs:
        status = ledger['runs'][job['run_id']][phase]
        state = status['state']
        if state == 'failed' and not launch['retry_failed']:
            blocked = True
            print(f'Failed {phase} requires --retry-failed --resume: {job["relative_path"]}')
            continue
        if completed(root, job, phase, plan):
            if not launch['resume'] and not (launch['fixture'] and state == 'complete') and not historical_job(job, launch['manifest']):
                raise FileExistsError(f'Completed {phase} exists. Re-run with --resume: {job["relative_path"]}')
            if state != 'complete':
                ledger['runs'][job['run_id']][phase] = {
                    'state': 'complete', 'verified_utc': timestamp(), 'previous_attempts': previous_attempts(status)}
            print(f'Verified {phase} complete: {job["relative_path"]}')
            continue
        if historical_job(job, launch['manifest']):
            raise ValueError('Historical regression detected; refusing to schedule baseline retraining')
        if state == 'complete':
            raise ValueError(f'Completed run is missing verified {phase} artifacts: {job["relative_path"]}')
        if state in ('running', 'interrupted') and not launch['resume']:
            raise RuntimeError(f'Incomplete {phase} requires --resume: {job["relative_path"]}')
        if state == 'running':
            status.update(state='interrupted', recovered_utc=timestamp(),
                          error='Previous launcher exited without a terminal record')
        pending.append(job)
    if launch['manifest']['schema_version'] == 2:
        pending.sort(key=lambda job: (-(duration(launch['summary'], job, phase) or 0), job['relative_path']))
    with (session/f'{phase}.tsv').open('w') as stream:
        for job in pending:
            protocol, model, context, seed = config_key(job['config'])
            fields = (job['run_id'], job['key'], job['relative_path'], protocol, model, context, seed,
                      job['config']['epochs'])
            print(*fields, sep='\t', file=stream)
    if blocked:
        (session/f'{phase}.blocked').touch()
    if launch['dry_run']:
        times = {job['run_id']: duration(launch['summary'], job, phase) for job in pending}
        if all(value is not None for value in times.values()):
            _, totals = placement(pending, list(launch['gpus']), lambda job: times[job['run_id']])
            print(f'{phase} estimated makespan: {max(totals.values())/3600:.2f} h')
    return ledger


def selected_jobs(launch):
    selected = set(launch['selected'])
    return [j for j in launch['manifest']['jobs'] if j['run_id'] in selected]


# 13. Structured worker progress and launch records

def safe_progress(path, *, phase, relative_path, pid, gpu, start_utc, elapsed, now=None):
    """Treat the worker’s atomic progress file as optional observational data."""
    progress = {}
    try:
        payload = read_json(path)
        written = datetime.fromisoformat(payload['time_utc'])
        current = now or datetime.now(timezone.utc)
        if datetime.fromisoformat(start_utc) <= written <= current and (current - written).total_seconds() <= 300:
            stages = ('loading', 'train', 'validation', 'checkpoint', 'evaluate', 'complete')
            if payload.get('stage') in stages:
                progress['stage'] = payload['stage']
            for field in ('epoch', 'epochs', 'step', 'steps', 'updates', 'documents'):
                value = payload.get(field)
                if type(value) is int and value >= 0:
                    progress[field] = value
            if payload.get('criterion') in CHECKPOINTS:
                progress['criterion'] = payload['criterion']
            progress['worker_time_utc'] = payload['time_utc']
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    return {**progress, 'relative_path': relative_path, 'phase': phase, 'elapsed_seconds': elapsed,
            'pid': pid, 'gpu': gpu, 'start_utc': start_utc}


def previous_attempts(state):
    if state['state'] == 'pending':
        return []
    return [*state.get('previous_attempts', []), {k: v for k, v in state.items() if k != 'previous_attempts'}]


def elapsed_seconds(start_utc):
    return max(0., (datetime.now(timezone.utc) - datetime.fromisoformat(start_utc)).total_seconds())


def progress_snapshot(root, launch, ledger, phase):
    jobs = selected_jobs(launch)
    status = ledger['runs']
    workers, remaining = {}, []
    counts = {p: Counter() for p in PROTOCOLS}
    hours = 0.
    for job in jobs:
        stages = status[job['run_id']]
        state = stages[phase]
        protocol = job['config']['dataset_protocol']
        counts[protocol][state['state']] += 1
        for attempt in stages.values():
            hours += attempt.get('allocated_gpu_hours', 0.)
            hours += sum(row.get('allocated_gpu_hours', 0.) for row in attempt.get('previous_attempts', []))
        planned = duration(launch['summary'], job, phase)
        if state['state'] == 'running':
            gpu = state['gpu']['visible_index']
            elapsed = elapsed_seconds(state['start_utc'])
            hours += elapsed/3600
            workers[str(gpu)] = safe_progress(
                root/job['relative_path']/'current-progress.json', phase=phase, relative_path=job['relative_path'],
                pid=state['pid'], gpu=state['gpu'], start_utc=state['start_utc'], elapsed=elapsed)
            remaining.append(max(0., planned - elapsed) if planned is not None else None)
    pending = [duration(launch['summary'], job, phase) for job in jobs
               if status[job['run_id']][phase]['state'] in ('pending', 'interrupted')]
    eta = None
    if all(value is not None for value in remaining + pending):
        totals = remaining + [0.] * (len(launch['gpus']) - len(remaining))
        for seconds in sorted(pending, reverse=True):
            i = min(range(len(totals)), key=totals.__getitem__)
            totals[i] += seconds
        eta = max(totals, default=0.)
    return dict(time_utc=timestamp(), phase=phase, workers=workers, protocol_counts=counts,
                eta_seconds=eta, allocated_gpu_hours=hours)


def append_event(root, job, phase, state, snapshot):
    protocol = job['config']['dataset_protocol']
    directory = root/protocol
    directory.mkdir(parents=True, exist_ok=True)
    completed_count = snapshot['protocol_counts'][protocol]['complete']
    event = {**state, 'time_utc': timestamp(), 'phase': phase, 'relative_path': job['relative_path'],
             'completed': completed_count, 'eta_seconds': snapshot['eta_seconds']}
    event.pop('previous_attempts', None)
    gpu = state['gpu']
    with (directory/'_progress.log').open('a') as log:
        print(f'{event["time_utc"]} {phase} {state["state"]} {job["relative_path"]} '
              f'GPU={gpu["visible_index"]} job={gpu["slurm_job_id"]} epoch={state.get("epoch", "-")} '
              f'elapsed={state.get("elapsed_seconds", 0):.1f}s completed={completed_count} '
              f'eta_s={event["eta_seconds"]} {state.get("error", "")}', file=log)
    with (directory/'_progress.jsonl').open('a') as log:
        print(json.dumps(event, allow_nan=False), file=log)
    print(f'{event["time_utc"]} GPU {gpu["visible_index"]} {phase} {state["state"]} '
          f'{job["relative_path"]} {state.get("error", "")}', flush=True)


def worker_error(path, code):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 4096))
            lines = stream.read().decode('utf-8', 'replace').splitlines()
        if lines:
            return f'worker exit {code}: {lines[-1][:400]}'
    except OSError:
        pass
    return f'worker exit {code}'


def report_phase_progress(root, launch, ledger, phase):
    snapshot = progress_snapshot(root, launch, ledger, phase)
    write_json(control_directory(root, launch['manifest'])/'_progress.json', snapshot)
    counts = snapshot['protocol_counts']
    eta = snapshot['eta_seconds']
    activity = ', '.join(f'{p} {c["complete"]}/{sum(c.values())} complete, {c["failed"]} failed, '
                         f'{c["pending"]} pending' for p, c in counts.items() if c)
    elapsed = elapsed_seconds(launch['start_utc'])
    print(f'{phase} | {activity} | elapsed {elapsed/60:.1f}m | GPU-hours '
          f'{snapshot["allocated_gpu_hours"]:.2f} | estimated remaining '
          f'{f"{eta/60:.1f}m" if eta is not None else "unknown"}')
    for gpu, progress in snapshot['workers'].items():
        print(f'  GPU {gpu} | {progress["relative_path"]} | {progress.get("stage", "starting")} '
              f'epoch {progress.get("epoch", "-")}/{progress.get("epochs", "-")} '
              f'batch {progress.get("step", "-")}/{progress.get("steps", "-")} '
              f'({progress["elapsed_seconds"]/60:.1f}m)')


def record_worker(root, launch, path, ledger, args):
    job = next(j for j in selected_jobs(launch) if j['run_id'] == args.run_id)
    phase, gpu = args.phase, launch['gpus'][str(args.gpu)]
    stages = ledger['runs'][job['run_id']]
    state = stages[phase]
    out = root/job['relative_path']
    if args.event == 'start':
        state = dict(state='running', gpu=gpu, pid=args.pid, start_utc=args.start_utc,
                     previous_attempts=previous_attempts(state))
        stages[phase] = state
    else:
        if state['state'] != 'running' or state['pid'] != args.pid:
            # The launcher can fail after spawning but before recording a start.
            if not args.interrupted:
                raise ValueError('Worker completion did not match its recorded PID')
            state = dict(state='running', gpu=gpu, pid=args.pid, start_utc=args.start_utc,
                         previous_attempts=previous_attempts(state))
            stages[phase] = state
        finish_worker(root, job, phase, state, args.exit_code, args.interrupted)
    write_json(path, ledger)
    append_event(control_directory(root, launch['manifest']), job, phase, state,
                 progress_snapshot(root, launch, ledger, phase))
    return 10 if state['state'] in ('failed', 'interrupted') else 0


def finish_worker(root, job, phase, state, exit_code, interrupted):
    out = root/job['relative_path']
    elapsed = elapsed_seconds(state['start_utc'])
    state.update(state='interrupted' if interrupted else 'failed', end_utc=timestamp(), exit_code=exit_code,
                 elapsed_seconds=elapsed, allocated_gpu_hours=elapsed/3600, active_gpu_allocation_count=1)
    if interrupted or exit_code != 0:
        state['error'] = worker_error(out/f'launcher-{phase}.log', exit_code)
        try:
            history = read_json(out/'training-history.json')['history']
            state['epochs_completed'] = history[-1]['epoch'] if history else 0
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return
    try:
        if not completed(root, job, phase):
            raise ValueError('Worker exited zero without verifiable artifacts')
        report = read_json(out/('train-report.json' if phase == 'train' else 'test-report.json'))
        if datetime.fromisoformat(report['start_utc']) >= datetime.fromisoformat(state['start_utc']):
            environment = read_json(out/f'{phase}-environment.json')
            if environment['gpu_uuid'] != state['gpu']['gpu_uuid']:
                raise ValueError('Worker report GPU differs from the launcher assignment')
            state['verified_gpu_uuid'] = environment['gpu_uuid']
        state.update(peak_gpu_allocated_bytes=report['peak_gpu_allocated_bytes'],
                     **{f'{phase}_seconds': report['duration_seconds']})
        if phase == 'train':
            state.update(epoch=report['history'][-1]['epoch'], epochs_completed=len(report['history']),
                         checkpoint_sizes=report['checkpoint_storage'])
        else:
            state['epoch'] = report['results'][report['primary']]['epoch']
        state['state'] = 'complete'
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        state['error'] = str(error)


def summarize_launch(root, launch, ledger, success):
    jobs = selected_jobs(launch)
    phases = launch['phases']
    states = ledger['runs']
    results = {phase: dict(Counter(states[j['run_id']][phase]['state'] for j in jobs)) for phase in phases}
    verified = success and all(row.get('complete', 0) == len(jobs) for row in results.values())
    devices = {stage['verified_gpu_uuid'] for j in jobs for phase in phases
               if (stage := states[j['run_id']][phase])['state'] == 'complete' and 'verified_gpu_uuid' in stage}
    windows = [(stage['start_utc'], stage['end_utc']) for j in jobs for phase in phases
               if (stage := states[j['run_id']][phase])['state'] == 'complete' and 'start_utc' in stage]
    peak = max((sum(start <= time < end for start, end in windows) for time, _ in windows), default=0)
    if launch['fixture'] and verified and len(jobs) >= len(launch['gpus']):
        # Resume may use a different subset. Previous verified dispatches remain in the ledger.
        selected_devices = {gpu['gpu_uuid'] for gpu in launch['gpus'].values()}
        if not launch['resume'] and (not selected_devices <= devices or peak < len(selected_devices)):
            print('Smoke outputs are complete, but confirmed GPU participation is incomplete', file=sys.stderr)
            verified = False
    control = control_directory(root, launch['manifest'])
    summary_path = control/'_launch-summary.json'
    previous = read_json(summary_path) if summary_path.exists() else {}
    preserve_verification = previous.get('verified') and (
        not verified or all(previous['phases'].get(phase, {}).get('complete', 0) >= results[phase]['complete']
                            for phase in phases))
    if (not preserve_verification and launch['manifest']['schema_version'] == 2 and launch['fixture'] and verified
            and len(jobs) == 32 and phases == ['train', 'evaluate']
            and all(j['config']['epochs'] == 1 for j in jobs)
            and min(j['config']['smoke_fixture']['benchmark_updates'] for j in jobs
                    if j['config']['dataset_protocol'] == 'original') > 0):
        updates = max(j['config']['smoke_fixture']['benchmark_updates'] for j in jobs)
        worker_results = {'/'.join(config_key(job['config'])[:3]): states[job['run_id']]['train'] for job in jobs}
        benchmark_summary(root, root/BENCHMARK.name, updates, worker_results)
    snapshot = progress_snapshot(root, launch, ledger, phases[-1])
    summary = dict(manifest_sha256=ledger['manifest_sha256'], fixture=launch['fixture'], start_utc=launch['start_utc'],
                   end_utc=timestamp(), elapsed_seconds=elapsed_seconds(launch['start_utc']),
                   phases=results, verified=verified, used_gpu_uuids=sorted(devices), peak_workers=peak,
                   allocated_gpu_hours=snapshot['allocated_gpu_hours'])
    if not preserve_verification:
        write_json(summary_path, summary)
    write_json(control/'_last-launch-summary.json', summary)
    print(json.dumps(summary, indent=2))
    return int(not verified)


def queue_artifacts(args):
    launch = read_json(args.session/'launch.json')
    root = Path(launch['root'])
    path, ledger = ledger_at(root, launch['manifest'])
    if args.action == 'activate':
        launch['start_utc'] = timestamp()
        write_json(args.session/'launch.json', launch)
        activate_launch(root, launch)
    elif args.action == 'queue':
        queue_phase(args.session, root, launch, ledger, args.phase)
        if not launch['dry_run']:
            write_json(path, ledger)
    elif args.action == 'freeze':
        freeze(root, selected_jobs(launch), launch['manifest'])
    elif args.action == 'event':
        return record_worker(root, launch, path, ledger, args)
    elif args.action == 'progress':
        report_phase_progress(root, launch, ledger, args.phase)
    elif args.action == 'summary':
        return summarize_launch(root, launch, ledger, args.success)


# 14. Explicit command line and process ownership

def arm_parent_exit():
    parent = os.environ.get('SENSDOC_LAUNCHER_PID')
    if parent is None:
        return
    import ctypes
    import signal

    # Kill the launched worker if the coordinator itself is killed before its
    # EXIT trap can run. Check the parent again to cover the startup race.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    if prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Unable to register launcher parent-death signal')
    if os.getppid() != int(parent):
        raise RuntimeError('The launch coordinator exited before the worker started')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith('--') and argv[0] not in ('--help',):
        argv.insert(0, 'worker')  # The documented flag-only form always means one experiment.
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    worker_arguments(operations.add_parser('worker', help='Train or evaluate one encoder'))
    manifest = operations.add_parser('manifest', help='Generate or verify the 96-run production manifest')
    manifest.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    modes = manifest.add_mutually_exclusive_group()
    modes.add_argument('--validate', action='store_true', help='Recompute all input fingerprints without writing')
    modes.add_argument('--replace-pending', action='store_true', help='Archive and refresh an unstarted manifest')
    migration = operations.add_parser('migrate-baseline', help='Install or verify canonical aliases for the historical cohort')
    migration.add_argument('--root', type=Path, default=BASELINE)
    migration.add_argument('--check', action='store_true')
    operations.add_parser('verify-chunk-caps', help='Verify long-encoder compatibility with the three clean chunkers')
    benchmark = operations.add_parser('benchmark', help='Recalculate estimates from verified training fixtures')
    benchmark.add_argument('--smoke-root', type=Path, required=True)
    benchmark.add_argument('--benchmark-summary', type=Path, required=True)
    benchmark.add_argument('--min-steady-updates', type=int, default=12)
    prepare = operations.add_parser('prepare', help='Verify inputs and prepare a launcher queue')
    prepare.add_argument('--session', type=Path, required=True)
    prepare.add_argument('--gpus', required=True)
    prepare.add_argument('--protocol', choices=(*PROTOCOLS, 'both'), default='both')
    prepare.add_argument('--model', choices=(*MODELS, 'all'), default='all')
    prepare.add_argument('--strategy', choices=('truncated', *STRATEGIES, 'full-context', 'all'), default='all')
    prepare.add_argument('--seeds', '--seed')
    prepare.add_argument('--phase', choices=('train', 'evaluate', 'all'), default='all')
    prepare.add_argument('--manifest', type=Path)
    prepare.add_argument('--benchmark-summary', type=Path, default=BENCHMARK)
    prepare.add_argument('--smoke-root', type=Path, default=SMOKE)
    prepare.add_argument('--smoke-epochs', type=int, choices=(1, 2), default=1)
    prepare.add_argument('--benchmark-updates', type=int, default=12)
    prepare.add_argument('--suite', choices=GROUPS)
    prepare.add_argument('--group', choices=tuple('ABCDE'), action='append')
    prepare.add_argument('--aggregation', choices=(*BUNDLES, 'all'), default='all')
    prepare.add_argument('--oof', type=Path)
    for option in ('--smoke', '--dry-run', '--resume', '--retry-failed'):
        prepare.add_argument(option, action='store_true')
    queue = operations.add_parser('queue-artifacts', help='Read and update structured launcher artifacts')
    queue.add_argument('--session', type=Path, required=True)
    queue.add_argument('action', choices=('activate', 'queue', 'freeze', 'event', 'progress', 'summary'))
    queue.add_argument('--phase', choices=('train', 'evaluate'))
    queue.add_argument('--event', choices=('start', 'finish'))
    queue.add_argument('--run-id')
    queue.add_argument('--gpu', type=int)
    queue.add_argument('--pid', type=int)
    queue.add_argument('--start-utc')
    queue.add_argument('--exit-code', type=int)
    queue.add_argument('--interrupted', action='store_true')
    queue.add_argument('--success', action='store_true')
    args = parser.parse_args(argv)
    if args.operation == 'worker':
        arm_parent_exit()
        return worker(args)
    if args.operation == 'manifest':
        path = args.manifest.resolve()
        if args.validate:
            if path == DEFAULT_MANIFEST and (path.parent/'manifest-history/canonical-baseline-v1.json').is_file():
                migrate_historical(path.parent, check_only=True)
            elif read_json(path) != production_manifest():
                raise ValueError('Production manifest differs from the verified configuration and inputs')
            print(f'96 verified production configurations | {fingerprint(read_json(path))}')
        else:
            create_manifest(path, args.replace_pending)
        return 0
    if args.operation == 'migrate-baseline':
        migrate_historical(args.root, check_only=args.check)
        return 0
    if args.operation == 'verify-chunk-caps':
        build_chunk_compatibility()
        return 0
    if args.operation == 'benchmark':
        if args.min_steady_updates < 1:
            parser.error('The steady update count must be positive')
        benchmark_summary(args.smoke_root, args.benchmark_summary, args.min_steady_updates)
        return 0
    if args.operation == 'prepare':
        return prepare_launch(args)
    return queue_artifacts(args)


if __name__ == '__main__':
    raise SystemExit(main())
