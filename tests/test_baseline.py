"""Small methodological regression checks for the Phase 1 baseline."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

import httpx
import numpy as np
from openai import APITimeoutError
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from sensdoc.data import DATA, LABELS, ROOT, STRATEGIES, file_sha, read_json, representation_path, write_json
from sensdoc.scoring import COST
from sensdoc.scoring import paired_group_bootstrap, scores


def numbered(name):
    path = ROOT / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ChunkChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = numbered('1.3-chunking')
        cls.budget = cls.chunks.Budget()

    def test_lossless_special_cases_and_shortcut(self):
        for text in ('\r\n Dr. Élie a payé 2.50 €.\n\n- à faire\r\n ', '  \n' + 'mot long répété ' * 1400 + '\n',
                     'Heading\n\n' + 'ABC0123' * 1100 + '\r\n'):
            result = self.chunks.make_chunks(text, STRATEGIES[0], self.budget)
            self.chunks.validate_chunks(text, result, self.budget)
            if self.budget.fits(text):
                self.assertEqual(len(result['chunks']), 1)
            else:
                self.assertGreater(len(result['chunks']), 1)
                self.assertIn('character-budget', {c['reason'] for c in result['segmentation']['forced_changes']})
        with self.assertRaises(ValueError):
            self.chunks.make_chunks(' \n', STRATEGIES[0], self.budget)

    def test_malformed_timeout_and_fallback(self):
        chunks = self.chunks
        self.assertEqual(chunks.parse_boundaries('{"boundaries":[0,1,3]}', 3), [0,1,3])
        for bad in ('text', '{"boundaries":[0,2]}', '{"boundaries":[0,1,1,3]}',
                    '{"boundaries":[false,3]}', '{"boundaries":[0,3],"label":"x"}'):
            with self.assertRaises(ValueError):
                chunks.parse_boundaries(bad, 3)
        cache = chunks.Gemma.__new__(chunks.Gemma)
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='garbled'), finish_reason='stop')],
                                usage=SimpleNamespace(prompt_tokens=256, completion_tokens=5))
        timeout = APITimeoutError(request=httpx.Request('POST', 'http://localhost/v1'))
        cache.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace()))
        cache.model = 'mock'
        text = 'Test de paragraphe. ' * 700
        cache.prompt_tokens = lambda _: 256
        with patch.object(cache.client.chat.completions, 'create', side_effect=[timeout, reply, reply], create=True), patch.object(chunks.time, 'sleep'):
            out = chunks.make_chunks(text, STRATEGIES[2], self.budget, cache)
        self.assertEqual(out['chunking_status'], 'fallback')
        self.assertEqual([x['status'] for x in out['segmentation']['blocks'][0]['attempts']],
                         ['APITimeoutError', 'JSONDecodeError', 'JSONDecodeError'])
        chunks.validate_chunks(text, out, self.budget)

    def test_real_training_sample(self):
        sample = self.chunks.sample_rows(DATA, self.budget, 16)
        expected = [r['doc_id'] for r in sample]
        reference = None
        for strategy in STRATEGIES:
            complete = {row['doc_id']: row for row in read_json(representation_path('clean', strategy, 'train'))}
            rows = [complete[doc_id] for doc_id in expected]
            identifiers = [r['doc_id'] for r in rows]
            self.assertEqual(len(set(identifiers)), len(rows))
            if reference is not None:
                self.assertEqual(reference, identifiers)
            reference = identifiers
            for row in rows:
                self.chunks.validate_chunks(row['text'], row, self.budget)
                if self.budget.fits(row['text']):
                    self.assertEqual(len(row['chunks']), 1)

    def test_corrective_gemma_request_and_retry_publication(self):
        repair = self.chunks.FallbackRepair.__new__(self.chunks.FallbackRepair)
        repair.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace()))
        repair.model = 'mock'
        repair.max_retries = 3
        repair.prompt_tokens = lambda _: 256

        def reply(body):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason='stop')],
                usage=SimpleNamespace(prompt_tokens=256, completion_tokens=5))

        with patch.object(repair.client.chat.completions, 'create', create=True, side_effect=[
                reply('{"boundaries":[0,3,2,4]}'), reply('{"boundaries":[0,2,4]}')]) as request:
            boundaries, attempts = repair.call([{'role': 'user', 'content': 'Numbered source'}], 4, 256)
        self.assertEqual(boundaries, [0, 2, 4])
        self.assertEqual([attempt['status'] for attempt in attempts],
                         ['invalid-boundary-order-or-coverage', 'ok'])
        self.assertIn('invalid-boundary-order-or-coverage', request.call_args.kwargs['messages'][0]['content'])
        self.assertIn('last value must be 4', request.call_args.kwargs['messages'][0]['content'])

        with TemporaryDirectory() as directory:
            data = Path(directory)
            pending = data / 'pending'
            first, second = data / 'original/rows.json', data / 'clean/rows.json'
            original_replace = self.chunks.os.replace

            def interrupt_once(source, target):
                if target == second:
                    raise OSError('interrupted retry publish')
                return original_replace(source, target)

            with patch.object(self.chunks.os, 'replace', side_effect=interrupt_once), self.assertRaises(OSError):
                self.chunks.publish_repairs(data, pending, {first: [1], second: [2]})
            self.assertEqual(read_json(first), [1])
            self.assertFalse(second.exists())
            self.chunks.publish_repairs(data, pending)
            self.assertEqual(read_json(second), [2])
            self.assertFalse(pending.exists())


class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = numbered('2.1-training-encoders')
        cls.training.load_training_dependencies()

    def test_pooling_and_cross_entropy(self):
        x = torch.tensor([[2., 4, 6, 8], [0, 0, 0, 0], [1, 2, 3, 4], [4, 3, 2, 1]], requires_grad=True)
        idx, count = torch.tensor([0, 0, 0, 1]), torch.tensor([3, 1])
        logits = self.training.mean_logits(x, idx, count)
        manual = torch.stack((x[:3].mean(dim=0), x[3]))
        torch.testing.assert_close(logits, manual)
        y = torch.tensor([1, 2])
        loss = torch.nn.functional.cross_entropy(logits, y)
        torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(manual, y))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad != 0).all())
        torch.testing.assert_close(x.grad[0], x.grad[2])
        single = self.training.mean_logits(x, torch.arange(4), torch.ones(4))
        torch.testing.assert_close(single, x)

    def test_partial_accumulation_matches_one_document_mean(self):
        m1, m2 = torch.nn.Linear(2, 4), torch.nn.Linear(2, 4)
        m2.load_state_dict(m1.state_dict())
        x, y = torch.ones((3, 2)), torch.tensor([0, 1, 3])
        oo = [torch.optim.SGD(m.parameters(), lr=.1) for m in (m1,m2)]
        schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.) for opt in oo]
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        for indices in (slice(0, 2), slice(2, 3)):
            torch.nn.functional.cross_entropy(m1(x[indices]), y[indices], reduction='sum').backward()
        torch.nn.functional.cross_entropy(m2(x), y).backward()
        advanced, _ = self.training.update_optimizer(m1, oo[0], scaler, schedulers[0], 3, 1000)
        self.assertTrue(advanced)
        self.assertEqual(schedulers[0].last_epoch, 1)
        oo[1].step()
        for a,b in zip(m1.parameters(), m2.parameters()):
            torch.testing.assert_close(a,b)

    def test_amp_overflow_does_not_step_scheduler(self):
        model = torch.nn.Linear(1,1)
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        scaler = torch.amp.GradScaler('cpu')
        scaler.scale(model(torch.ones(1,1)).sum()*float('inf')).backward()
        advanced, _ = self.training.update_optimizer(model,opt,scaler,scheduler,1,1000)
        self.assertFalse(advanced)
        self.assertEqual(scheduler.last_epoch,0)

    def test_cost_order_qwk_and_abstention(self):
        y = [0, 1, 2, 3]
        p = np.eye(4)[[1, 0, 0, 0]]
        m = scores(y, p)
        self.assertEqual(COST, [[0, 1, 4, 9], [3, 0, 1, 4], [12, 3, 0, 1], [27, 12, 3, 0]])
        np.testing.assert_array_equal(np.eye(4)[3] @ COST, [27, 12, 3, 0])
        self.assertEqual((m['ucr'], m['sucr'], m['ocr']), (.75, .5, .25))
        self.assertEqual(m['mean_realized_cost'], 43 / 4)
        self.assertEqual(m['restricted_to_public']['count'], 1)
        self.assertEqual(scores(y, np.eye(4))['qwk'], 1)
        self.assertIsNone(scores([0,0], np.eye(4)[[0,0]])['qwk'])
        a = scores(y, np.eye(4), decisions=[0, 4, 2, 3])
        self.assertEqual(a['accuracy'], .75)
        self.assertEqual(a['confusion_matrix'][1][4], 1)
        self.assertIsNone(a['mean_realized_cost'])

    def test_checkpoint_ties_and_patience(self):
        chosen, watchers = {}, {}
        vals = {'macro': {'f1': .7}, 'nll': .6, 'mean_realized_cost': .8}
        updates, resets = self.training.improvements(vals, chosen, watchers, .001)
        self.assertTrue(resets)
        self.assertEqual(set(updates), {'macro-f1', 'loss', 'cost'})
        chosen.update((k, {'value': v, 'epoch': 1}) for k,v in updates.items())
        self.assertEqual(self.training.improvements(vals, chosen, watchers, .001), ({}, False))
        vals['nll'] -= .0002
        self.assertEqual(self.training.improvements(vals, chosen, watchers, .001), ({'loss': vals['nll']}, False))
        vals['nll'] -= .003
        self.assertTrue(self.training.improvements(vals, chosen, watchers, .001)[1])

    def test_resume_metadata_round_trips_with_weights_only_loading(self):
        state = self.training.checkpoint_progress(
            [{'validation': {'ece': np.float64(.25)}}],
            {'loss': {'epoch': 1, 'value': np.float64(.5)}},
            {'loss': np.float64(.5)},
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'last-model.pt'
            self.training.atomic_torch(path, state)
            self.assertEqual(torch.load(path, weights_only=True), state)
            self.assertIs(type(state['history'][0]['validation']['ece']), float)

    def test_run_lock_excludes_another_worker_until_released(self):
        with TemporaryDirectory() as temporary:
            out = Path(temporary)/'run'
            with self.training.run_lock(out):
                with self.assertRaises(RuntimeError), self.training.run_lock(out):
                    self.fail('A second worker obtained the same run lock')
            with self.training.run_lock(out):
                self.assertTrue((out/'.lock').exists())

    def test_paired_group_bootstrap(self):
        y = [0, 0, 1, 2, 3]
        a = [0, 0, 1, 2, 3]
        b = [0, 0, 1, 1, 3]
        groups = ['duplicate', 'duplicate', 'b', 'c', 'd']
        result = paired_group_bootstrap(y, a, b, groups, draws=100)
        expected = scores(y, np.eye(4)[a])['macro']['f1'] - scores(y, np.eye(4)[b])['macro']['f1']
        self.assertAlmostEqual(result['difference'], expected)
        self.assertEqual((result['groups'], result['documents']), (4, 5))
        same = paired_group_bootstrap(y, a, a, groups, draws=100)
        self.assertEqual((same['difference'], same['lower95'], same['upper95']), (0., 0., 0.))

    def test_evaluation_freeze_gate(self):
        from sensdoc.scoring import evaluation_identity

        launcher = self.training
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            job = {'run_id': 'toy', 'key': 'synthetic', 'relative_path': 'toy',
                   'config': {'dataset_protocol': 'original'}}
            with self.assertRaises(RuntimeError):
                launcher.freeze(root, [job], {'jobs': [job]})
            out, job, _ = self.checkpoint_fixture(root, 'original', (1, 1, 1))
            predictions = out/'validation-predictions-epoch-1.json'
            matrix = [job] + [{**job, 'run_id': f'other-{i}'} for i in range(47)]
            real_completed = launcher.completed
            with patch.object(launcher, 'completed', side_effect=lambda directory, j, phase:
                              real_completed(directory, j, phase) if j == job else True), patch.object(
                                  launcher, 'freeze_selection', return_value={'file': 'fixture', 'sha256': 'check'}):
                launcher.freeze(root, [job], {'jobs': matrix})
                plan = read_json(root/'evaluation-plan.json')
                expanded = {**plan, 'runs': {**plan['runs'], 'another': {'key': 'unrelated'}}}
                self.assertEqual(evaluation_identity(plan, job), evaluation_identity(expanded, job))
                predictions.write_bytes(b'corrupted')
                with self.assertRaises(ValueError):
                    launcher.freeze(root, [job], {'jobs': matrix})

    def checkpoint_fixture(self, directory, protocol, epochs):
        LAST_STATE = self.training.LAST_STATE
        from sensdoc.scoring import snapshot_name
        from sensdoc.scoring import CHECKPOINTS

        model = torch.nn.Linear(2, 4)
        out = directory/'toy'
        out.mkdir()
        job = dict(run_id='toy', key='synthetic', relative_path='toy',
                   identity=dict(split_sha256='split', train_sha256='train', test_sha256='test', model={}),
                   config=dict(dataset_protocol=protocol, batch_size=1, model='bert',
                               context='truncated', seed=1729, aggregation='mean-logits', precision='fp32'))
        write_json(out/'run-config.json', {'job': job})
        selected = {}
        for criterion, epoch in zip(CHECKPOINTS, epochs):
            name = snapshot_name(epoch)
            sha = self.training.atomic_torch(out/name, self.training.torch_state(model, job, epoch), checksum=True)
            predictions = f'validation-predictions-epoch-{epoch}.json'
            write_json(out/predictions, [{'logits': [0, 0, 0, 0]}])
            selected[criterion] = dict(epoch=epoch, value=0.5, snapshot=name, weights_sha256=sha,
                                       predictions=predictions, predictions_sha256=file_sha(out/predictions))
        self.training.publish_index(out, selected, job)
        self.training.save_resume_state(out/LAST_STATE, model, job, max(epochs), {'optimizer': {}}, None)
        write_json(out/'train-report.json', dict(key=job['key'], completed=True,
                                                checkpoint_index_sha256=file_sha(out/'checkpoint-index.json')))
        return out, job, model

    def test_superseded_selection_and_interrupted_resume(self):
        LAST_STATE = self.training.LAST_STATE
        from sensdoc.scoring import snapshot_name
        from sensdoc.scoring import CHECKPOINTS

        with TemporaryDirectory() as temporary, patch.object(torch.cuda, 'synchronize'):
            out, job, model = self.checkpoint_fixture(Path(temporary), 'original', (1, 1, 1))
            last = out/LAST_STATE
            previous = file_sha(last)
            epoch2 = snapshot_name(2)
            wanted = {k: v.clone() for k, v in model.state_dict().items()}
            sha = self.training.atomic_torch(out/epoch2, self.training.torch_state(model, job, 2), checksum=True)
            self.assertEqual(sha, file_sha(out/epoch2))
            index = read_json(out/'checkpoint-index.json')['criteria']
            self.assertTrue(all((out/path).samefile(out/snapshot_name(1)) for path in CHECKPOINTS.values()))
            ref = dict(snapshot=epoch2, weights_sha256=sha)
            with patch.object(torch, 'save', side_effect=OSError('interrupted write')):
                with self.assertRaises(OSError):
                    self.training.save_resume_state(last, model, job, 2, {'optimizer': {}}, ref)
            self.assertEqual(file_sha(last), previous)
            self.assertEqual(self.training.verify_checkpoint(model, last, job)[0]['epoch'], 1)
            self.training.publish_index(out, index, job)
            self.assertFalse((out/epoch2).exists())
            self.assertTrue((out/snapshot_name(1)).exists())
            sha = self.training.atomic_torch(out/epoch2, self.training.torch_state(model, job, 2), checksum=True)
            ref['weights_sha256'] = sha
            self.training.save_resume_state(last, model, job, 2, {'optimizer': {}}, ref)
            for p in model.parameters():
                p.data.zero_()
            payload, _ = self.training.verify_checkpoint(model, last, job)
            self.assertNotIn('state_dict', payload)
            torch.testing.assert_close(model.state_dict(), wanted)
            selected = {name: dict(item, epoch=2, **ref) for name, item in index.items()}
            self.training.publish_index(out, selected, job)
            self.assertFalse((out/snapshot_name(1)).exists())
            self.assertTrue(all((out/path).samefile(out/epoch2) for path in CHECKPOINTS.values()))

    def test_frozen_evaluation_retention_and_repeat(self):
        launcher = self.training
        LAST_STATE, RETENTION, prune_completed = (self.training.LAST_STATE, self.training.RETENTION,
                                                 self.training.prune_completed)
        from sensdoc.scoring import CHECKPOINTS
        from sensdoc.scoring import prediction_rows
        from time import monotonic

        for protocol, epochs in (('original', (1, 2, 2)), ('original', (1, 1, 3)), ('clean', (1, 2, 3))):
            with self.subTest(protocol=protocol, epochs=epochs), TemporaryDirectory() as temporary:
                root = Path(temporary)
                out, job, model = self.checkpoint_fixture(root, protocol, epochs)
                with patch.object(torch.cuda, 'synchronize'), \
                        patch.object(torch.cuda, 'max_memory_allocated', return_value=0), \
                        patch.object(self.training, 'usage', return_value={'documents': 1}), \
                        patch.object(self.training, 'evaluate', return_value=(
                            {'support': 1}, [self.prediction_fixture('test')],
                            [{'index': 0, 'documents': 1, 'processed_encoder_tokens': 8, 'seconds': .1}])) as evaluate:
                    plan = {'schema_version': 2, 'primary': {'criterion': 'macro-f1'},
                            'tracks': list(CHECKPOINTS), 'validation_selections': {protocol: {'fixture': True}},
                            'runs': {job['run_id']: {'key': job['key'],
                                                    'index_sha256': file_sha(out/'checkpoint-index.json')}}}
                    write_json(root/'evaluation-plan.json', plan)
                    self.assertFalse(launcher.completed(root, job, 'evaluate', plan))
                    with self.assertRaises(FileNotFoundError):
                        prune_completed(out, job, plan)
                    self.assertTrue((out/LAST_STATE).exists())
                    evaluate.side_effect = RuntimeError('failed evaluation')
                    with self.assertRaises(RuntimeError):
                        self.training.frozen_evaluate(model, job, out, None, None, None, ('test', monotonic()), plan)
                    self.assertTrue(all((out/path).exists() for path in CHECKPOINTS.values()))
                    self.assertFalse((out/RETENTION).exists())
                    evaluate.reset_mock()
                    evaluate.side_effect = None
                    result = self.training.frozen_evaluate(model, job, out, None, None, None, ('test', monotonic()), plan)
                    self.assertEqual(evaluate.call_count, len(set(epochs)))
                    # A corrupted persisted evaluation must block every deletion.
                    predictions = out/result['results']['loss']['predictions']
                    backup = predictions.read_bytes()
                    predictions.write_bytes(b'bad')
                    with self.assertRaises(ValueError):
                        prune_completed(out, job, plan)
                    self.assertTrue((out/LAST_STATE).exists())
                    predictions.write_bytes(backup)
                    immutable = {path.name: file_sha(path) for path in out.glob('*.json')}
                    if protocol == 'original' and epochs == (1, 2, 2):
                        unlink = Path.unlink

                        def interrupted_remove(path, *args, **kwargs):
                            if path.name == CHECKPOINTS['loss']:
                                raise OSError('interrupted pruning')
                            return unlink(path, *args, **kwargs)

                        with patch.object(Path, 'unlink', interrupted_remove), self.assertRaises(OSError):
                            prune_completed(out, job, plan)
                        self.assertEqual(read_json(out/RETENTION)['state'], 'pruning')
                        self.assertFalse(launcher.completed(root, job, 'evaluate', plan))
                    prune_completed(out, job, plan)
                    journal = file_sha(out/RETENTION)
                    prune_completed(out, job, plan)
                    self.assertEqual(journal, file_sha(out/RETENTION))
                    self.assertFalse((out/LAST_STATE).exists())
                    self.assertTrue(launcher.completed(root, job, 'train'))
                    self.assertTrue(launcher.completed(root, job, 'evaluate', plan))
                    for (criterion, path), epoch in zip(CHECKPOINTS.items(), epochs):
                        self.assertEqual((out/path).exists(), protocol == 'clean' or epoch == epochs[0])
                        self.assertEqual(prediction_rows(out/result['results'][criterion]['predictions'])[0]['logits'],
                                         [1, 0, 0, 0])
                    self.assertEqual(immutable, {name: file_sha(out/name) for name in immutable})

    def test_storage_budget_counts_unique_weights_and_concurrent_writes(self):
        storage_budget = self.training.storage_budget
        sizes = {'tiny': {'weights_bytes': 10, 'full_resume_bytes': 30}}
        budget = storage_budget([('original', 'tiny'), ('clean', 'tiny')], 1, sizes)
        self.assertEqual(budget['permanent_weights_bytes'], [20, 30, 40])
        self.assertEqual(budget['barrier_expected_bytes'], 90)
        self.assertEqual(budget['barrier_upper_bytes'], 120)
        self.assertEqual(budget['concurrent_write_bytes'], 30)

    def test_manifest_binds_separate_train_and_test_chunk_hashes(self):
        runs = self.training

        with TemporaryDirectory() as temporary, patch.object(runs, 'tokenizer_files', return_value={}):
            root = Path(temporary)
            directory = root/'clean'
            directory.mkdir()
            write_json(directory/'split-manifest.json', {})
            context = 'semantic-chunks'
            entries = {}
            for split in ('train', 'test'):
                path = representation_path('clean', context, split, root)
                write_json(path, [split])
                entries[split] = {'sha256': file_sha(path)}
            write_json(directory/'chunking-manifest.json', {'strategies': {context: {
                'config': {'tokenizers': {'bert': {}}}, 'config_sha256': 'fixture', 'splits': entries}}})
            config = {'dataset_protocol': 'clean', 'context': context, 'model': 'bert'}
            train = runs.input_identity(config, include_test=False, data=root, resolved_model={'fixture': True})
            full = runs.input_identity(config, data=root, resolved_model={'fixture': True})
            self.assertNotIn('test_sha256', train)
            self.assertEqual(full['train_sha256'], entries['train']['sha256'])
            self.assertEqual(full['test_sha256'], entries['test']['sha256'])
            self.assertNotEqual(full['train_sha256'], full['test_sha256'])

    @staticmethod
    def prediction_fixture(role):
        logits = [1., 0., 0., 0.]
        return {
            'doc_id': 'sample', 'group_id': 'sample-family', 'text_sha256': 'source-hash',
            'role': role, 'source_split': 'test' if role == 'test' else 'train',
            'batch_index': 0, 'label': 'public', 'true_label_id': 0, 'predicted_label': 'public',
            'logits': logits, 'probabilities': (np.exp(logits)/np.exp(logits).sum()).tolist(),
            'chunk_count': 1, 'covered_source_tokens': 6, 'original_content_tokens': 6,
            'original_encoder_tokens': 8, 'processed_encoder_tokens': 8,
            'source_characters': 12, 'processed_character_span': [0, 12],
        }

    def test_prediction_alignment_reconstruction_and_atomic_write(self):
        from sensdoc.scoring import prediction_rows, save_predictions, verified_prediction

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, job, _ = self.checkpoint_fixture(root, 'clean', (1, 1, 1))
            c = job['config']
            c['context'] = 'semantic-chunks'
            row = self.prediction_fixture('validation')
            row.update(chunk_count=2, processed_character_span=None, chunk_predictions=[
                {'index': 0, 'source_characters': [0, 5], 'encoder_tokens': 4, 'logits': [2., 0., 0., 0.]},
                {'index': 1, 'source_characters': [5, 12], 'encoder_tokens': 4, 'logits': [0., 0., 0., 0.]},
            ])
            batches = [{'index': 0, 'documents': 1, 'processed_encoder_tokens': 8, 'seconds': .1}]
            path = root/'validation-predictions-epoch-1.json'
            artifact = save_predictions(path, job, [row], batches, role='validation', epoch=1)
            self.assertEqual(verified_prediction(path, artifact, ids=['sample'], role='validation', epoch=1), [row])
            with self.assertRaises(ValueError):
                verified_prediction(path, artifact, ids=['misaligned'])
            with patch('sensdoc.data.os.replace', side_effect=OSError('interrupted atomic publish')):
                with self.assertRaises(OSError):
                    save_predictions(path, job, [row], batches, role='validation', epoch=2)
            self.assertEqual(file_sha(path), artifact['sha256'])
            row['chunk_predictions'][0]['logits'][0] = 4.
            with self.assertRaises(ValueError):
                save_predictions(path, job, [row], batches, role='validation', epoch=1)
            legacy = root/'legacy.json'
            write_json(legacy, [row])
            self.assertEqual(prediction_rows(legacy), [row])

    def test_complete_three_seed_validation_ranking_and_pareto(self):
        from sensdoc.data import CONTEXTS, SEEDS
        from sensdoc.scoring import TRACKS, build_selection, metric_values
        cells = [(model, context) for model, contexts in CONTEXTS.items() for context in contexts]
        entries = []
        for index, (model, context) in enumerate(cells):
            for seed in SEEDS:
                metrics = metric_values({'macro': {'f1': .7 if index < 2 else .5}, 'nll': 1.,
                                         'qwk': .5, 'mean_realized_cost': 2. if index == 1 else 3.})
                entries.append({'configuration': f'{model}/{context}', 'seed': seed, 'split_sha256': 'x',
                                'tracks': {track: {'epoch': 1, 'metrics': metrics} for track in TRACKS}})
        result = build_selection('clean', entries)
        winner = '/'.join(cells[1])
        self.assertEqual(result['winners']['macro-f1']['conventional'], winner)
        self.assertEqual(result['pareto']['macro-f1'], [winner])
        self.assertEqual(result['aggregate']['macro-f1'][winner]['macro_f1']['sample_sd'], 0)
        with self.assertRaises(RuntimeError):
            build_selection('clean', entries[:-1])

    def test_frozen_clean_and_paired_test(self):
        from sensdoc.data import records
        cleaning = read_json(DATA/'audit/cleaning-manifest.json')
        original, clean = (read_json(DATA/protocol/'split-manifest.json') for protocol in ('original', 'clean'))
        self.assertEqual([len(x) for x in clean['partition_ids'].values()], [2845, 316, 816])
        self.assertEqual((cleaning['individually_reviewed_pairs'], cleaning['reported_pairs']), (114, 612))
        self.assertEqual(clean['cross_partition_pairs']['accepted'], 0)
        self.assertEqual(records('original', 'test'), records('clean', 'test'))
        self.assertEqual(original['partition_ids']['test'], clean['partition_ids']['test'])
        self.assertTrue(all(original['documents'][doc_id] == clean['documents'][doc_id]
                            for doc_id in clean['partition_ids']['test']))

    def test_reference_records_and_paired_cohort(self):
        from sensdoc.scoring import paired_intervals, references
        from sensdoc.data import BASELINE
        paper, history = references(BASELINE)
        self.assertIsNone(paper['averaging'])
        self.assertEqual(paper['rows'][-1]['f1'], 90.80)
        self.assertEqual(history['seed'], 42)
        self.assertEqual(history['rows'][1]['f1'], 93.66)
        cohort = [(f'id-{i}', label, family, 'hash') for i, (label, family) in enumerate(
            [(0, 'repeat'), (0, 'repeat'), (1, 'b'), (2, 'c'), (3, 'd')])]
        identical = [[0, 0, 1, 2, 3], [0, 0, 1, 2, 3]]
        result = paired_intervals(cohort, [identical] * 3, draws=30, seed=42)
        self.assertEqual(result['families'], 4)
        self.assertEqual(result['macro_f1'], [0., 0.])
        self.assertEqual(result['mean_realized_cost'], [0., 0.])


class ProgressChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = numbered('2.1-training-encoders')

    def test_worker_progress_is_optional_and_cannot_override_the_queue(self):
        from datetime import datetime

        authority = dict(phase='train', relative_path='clean/model/run', elapsed=42, pid=123,
                         gpu={'visible_index': 0}, start_utc='2026-12-01T10:00:00+00:00')
        observed = {**authority, 'elapsed_seconds': authority['elapsed']}
        observed.pop('elapsed')
        now = datetime.fromisoformat('2026-12-01T10:01:00+00:00')
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'current-progress.json'

            def progress():
                return self.training.safe_progress(path, **authority, now=now)

            self.assertEqual(progress(), observed)  # Missing.
            for payload in ({}, [], {'time_utc': None}, {'time_utc': '2026-12-01T09:59:59+00:00'}):
                write_json(path, payload)
                self.assertEqual(progress(), observed)
            path.write_text('{"stage": "load')
            self.assertEqual(progress(), observed)
            for stage in ('loading', 'train', 'validation', 'checkpoint', 'complete'):
                write_json(path, {**observed, 'stage': stage, 'phase': 'worker-value',
                                  'relative_path': 'wrong-path', 'elapsed_seconds': 999, 'pid': 0, 'gpu': 99,
                                  'start_utc': 'wrong-start', 'time_utc': '2026-12-01T10:00:30+00:00',
                                  'epoch': 1, 'epochs': 10, 'step': ['malformed']})
                self.assertEqual(progress(), {**observed, 'stage': stage, 'epoch': 1, 'epochs': 10,
                                              'worker_time_utc': '2026-12-01T10:00:30+00:00'})
            self.assertEqual(self.training.safe_progress(
                path, **authority, now=datetime.fromisoformat('2026-12-01T10:07:00+00:00')), observed)


MOCK_LAUNCHER_PYTHON = r"""
import importlib.util
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path.cwd()/'scripts'))
from sensdoc.data import file_sha, read_json, write_json
from sensdoc.scoring import CHECKPOINTS, evaluation_identity, save_predictions

args = sys.argv[1:]
if args[0] == '-u':
    args.pop(0)
spec = importlib.util.spec_from_file_location('encoders', args.pop(0))
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
test = Path(os.environ['ENCODER_TEST_ROOT'])
settings = read_json(test/'settings.json')


def flag(name):
    return args[args.index(name) + 1]


def wait_for(*names):
    deadline = time.monotonic() + 60
    while not all((test/name).exists() for name in names):
        if time.monotonic() > deadline:
            raise TimeoutError(names)
        time.sleep(.025)


if args[0] == 'prepare':
    stage.SMOKE = test
    stage.smoke_manifest = lambda options: read_json(test/'fixture.json')
    stage.preflight = lambda *a, **k: None
    stage.allocated_gpus = lambda indices, **kw: {
        i: dict(visible_index=i, physical_index=i+4, gpu_uuid=f'GPU-fixture-{test.name}-{i}',
                gpu='Mock CUDA', total_mib=46068, used_mib=0, busy=False, slurm_job_id='test')
        for i in indices}
elif args[0] == 'queue-artifacts' and 'event' in args and '--event' in args and flag('--event') == 'start':
    if settings.get('coordinator_failure'):
        wait_for('entered-bert-train')
        raise RuntimeError('Injected coordinator failure')
elif args[0] == 'queue-artifacts' and 'freeze' in args and settings.get('freeze_failure'):
    raise RuntimeError('Injected freeze failure')
elif args[0] == 'worker':
    stage.arm_parent_exit()
    started = stage.timestamp()
    manifest = Path(flag('--manifest'))
    root = Path(flag('--output-root'))
    phase, model = flag('--phase'), flag('--model')
    gpu, run_id = os.environ['CUDA_VISIBLE_DEVICES'], flag('--run-id')
    job = next(row for row in read_json(manifest)['jobs'] if row['run_id'] == run_id)
    assert job['config']['model'] == model
    out = root/job['relative_path']
    out.mkdir(parents=True, exist_ok=True)
    (test/f'entered-{model}-{phase}').write_text(str(os.getpid()))
    write_json(out/'current-progress.json', {'time_utc': stage.timestamp(), 'phase': phase, 'stage': 'loading'})
    if settings.get('hold') and model == 'bert' and phase == 'train':
        (out/stage.LAST_STATE).write_text('interrupted fixture')
        time.sleep(120)
    if settings.get('dynamic') and phase == 'train':
        if model == 'bert':
            wait_for('entered-mmbert-train')
        if model in ('mmbert', 'xlmr'):
            wait_for('entered-mmbert-train', 'entered-xlmr-train')
        if model == 'longformer':
            wait_for('entered-bert-train')
    if settings.get('fail') == [model, phase]:
        print('Injected model/phase failure', flush=True)
        sys.exit(23)
    if phase == 'train' and (out/stage.LAST_STATE).exists():
        assert '--resume' in args and (out/stage.LAST_STATE).read_text() == 'interrupted fixture'
        (test/'resumed-checkpoint').touch()
    write_json(out/f'{phase}-environment.json', {'gpu_uuid': gpu})
    write_json(out/'run-config.json', {'job': job})
    report = dict(schema_version=2, key=job['key'], completed=True, fixture=True,
                  start_utc=started, duration_seconds=.01, peak_gpu_allocated_bytes=0)
    role = 'validation' if phase == 'train' else 'fixture-evaluation'
    doc_id = job['config']['smoke_fixture'][('validation_ids' if phase == 'train' else 'evaluation_ids')][0]
    row = dict(doc_id=doc_id, group_id=doc_id, text_sha256='fixture', role=role, source_split='train',
               batch_index=0, label='public', true_label_id=0, predicted_label='public', logits=[0.]*4,
               probabilities=[.25]*4, chunk_count=1, covered_source_tokens=1, original_content_tokens=1,
               original_encoder_tokens=3, processed_encoder_tokens=3, source_characters=1,
               processed_character_span=[0, 1])
    batches = [dict(index=0, documents=1, processed_encoder_tokens=3, seconds=.001)]
    metrics = dict(support=1, macro={'f1': .25}, nll=1.3863, mean_realized_cost=0.,
                   seconds=.01, batch_forward_seconds=.001, processed_encoder_tokens=3)
    if phase == 'train':
        weight = out/'.best-epoch-1.pt'
        weight.write_bytes(b'fixture weights')
        sha = file_sha(weight)
        pred = save_predictions(out/'validation-predictions-epoch-1.json', job, [row], batches,
                                role=role, epoch=1, checkpoint_sha256=sha, fixture=True)
        selection = dict(epoch=1, snapshot=weight.name, weights_sha256=sha,
                         predictions=pred['file'], predictions_sha256=pred['sha256'])
        stage.publish_index(out, dict.fromkeys(CHECKPOINTS, selection), job)
        (out/stage.LAST_STATE).write_text('recoverable')
        write_json(out/'train-report.json', dict(report, checkpoint_storage={},
                   checkpoint_index_sha256=file_sha(out/'checkpoint-index.json'),
                   history=[dict(epoch=1, validation=metrics, validation_predictions=pred)]))
    else:
        plan = read_json(Path(flag('--evaluation-plan')))
        stage.verify_evaluation_freeze(root, plan, job, manifest)
        index = read_json(out/'checkpoint-index.json')
        sha = index['criteria']['macro-f1']['weights_sha256']
        pred = save_predictions(out/'test-predictions-epoch-1.json', job, [row], batches,
                                role=role, epoch=1, checkpoint_sha256=sha, fixture=True)
        result = dict(epoch=1, metrics=metrics, checkpoint_sha256=sha,
                      predictions=pred['file'], predictions_sha256=pred['sha256'])
        write_json(out/'test-report.json', dict(report, primary='macro-f1', coverage={'documents': 1},
                   evaluation_plan_key=evaluation_identity(plan, job), results=dict.fromkeys(CHECKPOINTS, result)))
        stage.prune_completed(out, job, plan)
    write_json(out/'current-progress.json', {'time_utc': stage.timestamp(), 'phase': phase, 'stage': 'complete'})
    sys.exit(0)

sys.exit(stage.main(args))
"""


class LauncherChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = numbered('2.1-training-encoders')

    def setUp(self):
        directory = TemporaryDirectory(prefix='sensdoc-launcher-')
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        mock = self.directory/'mock-python'
        mock.write_text(f'#!{sys.executable}\n' + MOCK_LAUNCHER_PYTHON)
        mock.chmod(0o700)
        smi = self.directory/'nvidia-smi'
        smi.write_text('#!/bin/sh\nexit 0\n')
        smi.chmod(0o700)
        self.env = {**os.environ, 'PYTHON_BIN': str(mock), 'ENCODER_TEST_ROOT': str(self.directory),
                    'PATH': f'{self.directory}:{os.environ["PATH"]}', 'OPENBLAS_NUM_THREADS': '1'}
        write_json(self.directory/'settings.json', {})

    def cohort(self, *models):
        from sensdoc.data import fingerprint
        from sensdoc.scoring import RETENTION_POLICY, job_for

        jobs = []
        for model in models:
            config = self.training.config_for(model, 'truncated', 'clean', 1729)
            config.update(epochs=1, smoke_fixture=dict(benchmark_updates=0, fit_ids=['train'],
                          validation_ids=['validation'], evaluation_ids=['evaluation']))
            inputs = dict(split_sha256=file_sha(DATA/'clean/split-manifest.json'), train_sha256='training',
                          model={}, code_sha256={})
            jobs.append(job_for(config, inputs))
        manifest = dict(schema_version=2, checkpoint_retention=RETENTION_POLICY, jobs=jobs,
                        fixture_scope=[list(self.training.config_key(job['config'])) for job in jobs])
        write_json(self.directory/'fixture.json', manifest)
        self.root = self.directory/'runs'/fingerprint(manifest)
        self.jobs = {job['config']['model']: job for job in jobs}

    def command(self, *flags, gpus='0,1'):
        return ['bash', str(ROOT/'slurm/2.1-training-encoders.sh'), '--gpus', gpus, '--smoke',
                '--smoke-root', str(self.directory), '--benchmark-summary', str(self.directory/'missing.json'), *flags]

    def launch(self, *flags, gpus='0,1'):
        command = self.command(*flags, gpus=gpus)
        with subprocess.Popen(command, env=self.env, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, start_new_session=True) as process:
            try:
                output, _ = process.communicate(timeout=240)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    output, _ = process.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate(timeout=30)
                self.fail(f'Mock launcher exceeded its timeout.\n{output}')
        return subprocess.CompletedProcess(command, process.returncode, output)

    def status(self, model, phase='train'):
        return read_json(self.root/'_manifest-status.json')['runs'][self.jobs[model]['run_id']][phase]

    def test_dry_run_does_not_create_run_files_or_execute_workers(self):
        self.cohort('bert', 'longformer')
        result = self.launch('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('--model bert', result.stdout)
        self.assertIn('--phase evaluate --evaluation-plan', result.stdout)
        self.assertEqual(result.stdout.count('Hypothetical GPU'), 4)
        self.assertFalse(self.root.exists())
        self.assertEqual(list(self.directory.glob('entered-*')), [])

    def test_dynamic_queue_freeze_evaluate_and_skip_verified_runs(self):
        self.cohort('bert', 'longformer', 'mmbert', 'xlmr')
        write_json(self.directory/'settings.json', {'dynamic': True})
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout)
        bert, longformer, mmbert, xlmr = (self.status(model) for model in ('bert', 'longformer', 'mmbert', 'xlmr'))
        self.assertEqual(longformer['gpu'], mmbert['gpu'])
        self.assertNotEqual(bert['gpu'], mmbert['gpu'])
        self.assertLess(mmbert['start_utc'], bert['end_utc'])
        self.assertLess(xlmr['start_utc'], mmbert['end_utc'])
        self.assertLessEqual(max(item['end_utc'] for item in (bert, longformer, mmbert, xlmr)),
                             min(self.status(model, 'evaluate')['start_utc'] for model in self.jobs))
        plan = read_json(self.root/'evaluation-plan.json')
        self.assertEqual(len(plan['runs']), 4)
        for job in self.jobs.values():
            out = self.root/job['relative_path']
            self.assertFalse((out/self.training.LAST_STATE).exists())
            self.assertEqual(read_json(out/self.training.RETENTION)['state'], 'complete')
        ledger = file_sha(self.root/'_manifest-status.json')
        resumed = self.launch('--resume')
        self.assertEqual(resumed.returncode, 0, resumed.stdout)
        self.assertEqual(resumed.stdout.count('Verified '), 8)
        self.assertEqual(ledger, file_sha(self.root/'_manifest-status.json'))

    def test_completed_smoke_rechecks_without_replacing_verified_summary(self):
        self.cohort('bert')
        first = self.launch(gpus='0')
        self.assertEqual(first.returncode, 0, first.stdout)
        summary = self.root/'_launch-summary.json'
        original = summary.read_bytes()
        repeated = self.launch(gpus='0')
        self.assertEqual(repeated.returncode, 0, repeated.stdout)
        self.assertIn('Verified train complete:', repeated.stdout)
        self.assertIn('Verified evaluate complete:', repeated.stdout)
        self.assertNotIn(' train running ', repeated.stdout)
        self.assertNotIn(' evaluate running ', repeated.stdout)
        self.assertEqual(summary.read_bytes(), original)
        self.assertTrue(read_json(self.root/'_last-launch-summary.json')['verified'])

        write_json(self.directory/'settings.json', {'freeze_failure': True})
        failed = self.launch(gpus='0')
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertIn('Injected freeze failure', failed.stdout)
        self.assertFalse(read_json(self.root/'_last-launch-summary.json')['verified'])
        self.assertEqual(summary.read_bytes(), original)

    def test_worker_failure_blocks_freeze_and_evaluation_can_retry(self):
        self.cohort('bert')
        write_json(self.directory/'settings.json', {'fail': ['bert', 'train']})
        failed = self.launch(gpus='0')
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertEqual((self.status('bert')['state'], self.status('bert')['exit_code']), ('failed', 23))
        self.assertFalse((self.root/'evaluation-plan.json').exists())
        self.assertIn('Injected model/phase failure', self.status('bert')['error'])
        write_json(self.directory/'settings.json', {'fail': ['bert', 'evaluate']})
        failed_eval = self.launch('--retry-failed', '--resume', gpus='0')
        self.assertNotEqual(failed_eval.returncode, 0, failed_eval.stdout)
        self.assertEqual(self.status('bert')['state'], 'complete')
        self.assertEqual(self.status('bert', 'evaluate')['state'], 'failed')
        out = self.root/self.jobs['bert']['relative_path']
        self.assertTrue((out/self.training.LAST_STATE).exists())
        trained = file_sha(out/'train-report.json')
        write_json(self.directory/'settings.json', {})
        retried = self.launch('--phase', 'evaluate', '--resume', '--retry-failed', gpus='0')
        self.assertEqual(retried.returncode, 0, retried.stdout)
        self.assertEqual(self.status('bert', 'evaluate')['previous_attempts'][0]['exit_code'], 23)
        self.assertEqual(file_sha(out/'train-report.json'), trained)
        self.assertFalse((out/self.training.LAST_STATE).exists())

    def test_coordinator_interrupt_cleans_up_and_resume_reuses_state(self):
        self.cohort('bert')
        write_json(self.directory/'settings.json', {'hold': True})
        log = self.directory/'interrupted.log'
        with log.open('w') as stream, subprocess.Popen(self.command(gpus='0'), env=self.env, cwd=ROOT,
                                                      stdout=stream, stderr=subprocess.STDOUT,
                                                      start_new_session=True) as process:
            try:
                progress = self.root/self.jobs['bert']['relative_path']/self.training.LAST_STATE
                deadline = time.monotonic() + 30
                while not progress.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue(progress.exists(), log.read_text())
                process.send_signal(signal.SIGTERM)
                self.assertEqual(process.wait(timeout=30), 143, log.read_text())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
        pid = int((self.directory/'entered-bert-train').read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual(self.status('bert')['state'], 'interrupted')
        self.assertFalse((self.root/'evaluation-plan.json').exists())
        write_json(self.directory/'settings.json', {})
        resumed = self.launch('--resume', gpus='0')
        self.assertEqual(resumed.returncode, 0, resumed.stdout)
        self.assertTrue((self.directory/'resumed-checkpoint').exists())
        self.assertEqual(self.status('bert')['previous_attempts'][0]['state'], 'interrupted')

    def test_unexpected_coordinator_error_cleans_up_started_worker(self):
        self.cohort('bert')
        write_json(self.directory/'settings.json', {'hold': True, 'coordinator_failure': True})
        failed = self.launch(gpus='0')
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertIn('Injected coordinator failure', failed.stdout)
        pid = int((self.directory/'entered-bert-train').read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual(self.status('bert')['state'], 'interrupted')
        self.assertFalse((self.root/'evaluation-plan.json').exists())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('chunk', 'training', 'launcher', 'all', 'both'), default='all')
    args = parser.parse_args(argv)
    suite = unittest.TestSuite()
    groups = (('chunk', ChunkChecks), ('training', TrainingChecks), ('launcher', ProgressChecks),
              ('launcher', LauncherChecks))
    for name, cls in groups:
        if args.group in (name, 'all') or args.group == 'both' and name != 'launcher':
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())


if __name__ == '__main__':
    raise SystemExit(main())
