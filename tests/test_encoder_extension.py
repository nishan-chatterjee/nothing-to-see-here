"""Focused CPU checks for bundles, fold boundaries and adaptive policy observability."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/file)
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


ENCODER = load('encoder_extension', '2.1-training-encoders.py')
POLICY = load('policy_extension', '2.4-oof-policy-learning.py')
DESIGN = load('oof_design', '2.4-oof-design.py')
ENCODER.load_training_dependencies()


class EncoderBundles(unittest.TestCase):
    def test_exact_catalogue(self):
        for suite, count in (('baseline', 16), ('semantic', 38), ('core', 82), ('full', 97)):
            rows = list(ENCODER.catalogue(suite))
            self.assertEqual(len(rows), count)
            self.assertEqual(len({entry[1:] for entry in rows}), count)
        with self.assertRaises(ValueError):
            ENCODER.config_for('bert', 'truncated', 'clean', 1729, aggregation='ordinal-max')
        with self.assertRaises(ValueError):
            ENCODER.config_for('longformer', 'semantic-chunks', 'original', 1729)
        self.assertEqual(ENCODER.config_for('mmbert', 'semantic-chunks', 'clean', 1729)['max_length'], 512)

    def test_smooth_probability_pool_is_masked_invariant_and_finite(self):
        z = torch.tensor([[2., -2, 4, .1], [.2, 9., -2, -2], [3., 2, 1, 0]], requires_grad=True)
        counts, indices = torch.tensor([2, 1]), torch.tensor([0, 0, 1])
        a = ENCODER.smooth_evidence(z, indices, counts, 4.)
        b = ENCODER.smooth_evidence(z + torch.tensor([[10], [-6], [1]]), indices, counts, 4.)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[1], z[2].log_softmax(0))
        beta_one = ENCODER.smooth_evidence(z, indices, counts, 1.)
        torch.testing.assert_close(beta_one[0].exp(), z[:2].softmax(1).mean(0))
        a.square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_ordinal_valid_distribution_and_loss(self):
        class Ordinal(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ordinal_score = torch.nn.Linear(8, 1)
                self.ordinal_increments = torch.nn.Parameter(torch.zeros(2))
                self.document_parameters = {'probability_floor': 1e-8}
        model = Ordinal()
        hidden = torch.randn(4, 8)
        counts, indices = torch.tensor([3, 1]), torch.tensor([0, 0, 0, 1])
        for option in ('ordinal-mean', 'ordinal-max'):
            model.document_aggregation = option
            logits, chunk_logits, auxiliary = ENCODER.pool_learned(model, None, hidden, indices, counts)
            q = auxiliary['ordinal_cumulative']
            self.assertTrue((torch.diff(q, dim=1) <= 0).all())
            torch.testing.assert_close(logits.softmax(1).sum(dim=1), torch.ones(2))
            torch.testing.assert_close(logits[1].softmax(0), chunk_logits[3].softmax(0))
            loss = ENCODER.document_loss(logits, torch.tensor([0, 3]), auxiliary)
            loss.backward()
            self.assertTrue(torch.isfinite(model.ordinal_score.weight.grad).all())

    def test_historical_alias_cannot_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/'r/old').mkdir(parents=True)
            (root/'r/bundle').mkdir()
            path = root/'r/bundle/old'
            signature = {'runs': [dict(run_id='x', provenance_path='r/old', canonical_path='r/bundle/old')]}
            path.symlink_to('../old')
            ENCODER.verified_historical_paths(root, signature)
            path.unlink()
            path.symlink_to('/tmp')
            with self.assertRaises(ValueError):
                ENCODER.verified_historical_paths(root, signature)


class SequentialPolicies(unittest.TestCase):
    def test_stop_and_bill_only_executed_documents(self):
        calls = {}
        def provider(name, idx):
            calls[name] = idx.tolist()
            return np.tile([5., 1, 0, -5], (len(idx), 1))
        spec = dict(family='context', models=['truncated', 'additional'], decision='risk',
                    calibrated=True, max_calls=2, max_reference_tokens=512)
        fit = {'temperature': {'truncated': 1., 'additional': 1.}}
        bills = {'truncated': np.full(3, .003), 'additional': np.full(3, .020)}
        result = POLICY.execute(spec, fit, provider, np.array([3,900,512]), ['u','v','w'], bills)
        self.assertEqual(calls, {'truncated': [0,1,2], 'additional': [1]})
        np.testing.assert_array_equal(result['call_count'], [1,2,1])
        np.testing.assert_allclose(result['amortised_seconds'], [.003,.023,.003])
        calls.clear()
        spec.update(direct=True,max_calls=1)
        result = POLICY.execute(spec, fit, provider, np.array([3,900,512]), ['u','v','w'], bills)
        self.assertEqual(calls, {'truncated': [0,2], 'additional': [1]})
        np.testing.assert_allclose(result['amortised_seconds'], [.003,.02,.003])

    def test_severe_signal_depends_on_available_posterior(self):
        p = np.array([[.4,.1,.1,.4],[.4,.1,.1,.4],[.4,.1,.1,.4]])
        result = POLICY.signal('severe', p, np.array([0,1,2]), None, None)
        np.testing.assert_allclose(result, [.5,.4,0.])

    def test_exact_folds_reject_held_out_membership_in_checkpoint_selection(self):
        source = DESIGN.read_json(DESIGN.SPLIT_FILE)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'design.json'
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                DESIGN.freeze_encoder_design(source, path)
            roles = DESIGN.read_json(path)['roles']
            ENCODER.verify_oof_roles(roles, fixture=False)
            roles['fold-0']['checkpoint_validation'][0] = roles['refit']['assessment'][0]
            with self.assertRaises(ValueError):
                ENCODER.verify_oof_roles(roles, fixture=False)

    def test_holm_and_family_bootstrap_identical_actions(self):
        labels = np.tile(np.arange(4),4)
        families = np.repeat(np.arange(8),2)
        results = POLICY.paired_uncertainty(labels, families, labels, {'same':labels})
        for value in results['same'].values():
            self.assertEqual(value['effect'],0)
            self.assertEqual(value['ci95'],[0.,0.])
            self.assertEqual(value['p_holm'],1.)
            self.assertTrue(value['within_practical_band'])


if __name__ == '__main__':
    unittest.main()
