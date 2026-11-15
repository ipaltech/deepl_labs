"""Незалежні тести математики й контрактів без датасету та pretrained-ваг."""

import tempfile
import unittest
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torchvision.models import resnet18

from data import make_transform, read_split
from metrics import effects, macro_f1, select_run, typical_errors
from model import RUNS, configure_runtime, set_train_mode, validate_model
from utils import read_json


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_runtime()

    def test_f1_counts_absent_classes_and_rejects_nan(self):
        logits = np.eye(6)[[0, 0, 2]]
        self.assertAlmostEqual(macro_f1([0, 1, 2], logits), (2/3 + 1)/6)
        with self.assertRaises(ValueError):
            macro_f1([0], np.full((1, 6), np.nan))

    def test_effects_and_selection_use_regime_means(self):
        scores = dict(zip(RUNS, [0.4, 0.9, 0.7, 0.8, 0.85, 0.85, 0.85]))
        e = effects(scores)
        self.assertAlmostEqual(e["delta_pre"], 0.4)
        self.assertAlmostEqual(e["delta_unf"], 0.05)
        self.assertAlmostEqual(e["delta_total"], 0.45)
        self.assertAlmostEqual(e["R"], 0.2)
        self.assertEqual(select_run(scores), ("unfreeze", 1))
        self.assertEqual(select_run(dict.fromkeys(RUNS, 0.5)), ("scratch", 1))
        with self.assertRaises(ValueError):
            effects({("scratch", 1): 0.5})

    def test_error_pair_ties_lexicographic_names_and_fallback(self):
        labels = np.array([0, 0, 0, 1, 1, 2])
        pred = np.array([1, 1, 1, 0, 0, 2])
        names = ["9.jpg", "10.jpg", "2.jpg", "4.jpg", "3.jpg", "1.jpg"]
        rows = [{"file": n} for n in names]
        logits = np.eye(6)[pred] * 3
        matrix = confusion_matrix(labels, pred, labels=range(6))
        errors = typical_errors(rows, labels, logits, matrix)
        self.assertEqual([e["file"] for e in errors], ["10.jpg", "3.jpg", "2.jpg", "4.jpg", "9.jpg"])
        self.assertTrue(all(0 < e["probability"] < 1 for e in errors))
        self.assertEqual(typical_errors(rows, labels, np.eye(6)[labels], np.diag([3, 2, 1, 0, 0, 0])), [])
        matrix[0, 1] = matrix[1, 0] = 2
        self.assertEqual(typical_errors(rows, labels, logits, matrix, 2)[0]["true"], 0)

    def test_short_images_keep_all_pixels_pipeline_shape(self):
        image = Image.new("RGB", (150, 113), (255, 0, 0))
        for train in (True, False):
            result = make_transform(train)(image)
            self.assertEqual(result.shape, (3, 160, 160))
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue(torch.isfinite(result).all())
        self.assertAlmostEqual(float(make_transform(False)(image)[0, 0, 0]), (1 - 0.485)/0.229, places=6)

    def test_csv_rejects_path_traversal_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "split.csv"
            path.write_text("file,label,part\n2.jpg,forest,validation\n1.jpg,forest,validation\n", encoding="utf-8")
            self.assertEqual([r['file'] for r in read_split(path)], ['2.jpg', '1.jpg'])
            path.write_text("file,label,part\n../1.jpg,forest,test\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_split(path)

    def test_parameter_counts_and_bn_modes_without_weights(self):
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(512, 6)
        for regime in ("scratch", "frozen", "unfreeze"):
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(regime == 'scratch' or name.startswith('fc.')
                                         or (regime == 'unfreeze' and name.startswith('layer4.')))
            groups = ([{'params': list(model.parameters()), 'lr': 3e-3}] if regime == 'scratch'
                      else [{'params': list(model.fc.parameters()), 'lr': 3e-3}])
            if regime == 'unfreeze':
                groups.append({'params': list(model.layer4.parameters()), 'lr': 3e-4})
            optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
            validate_model(model, optimizer, regime)
            model.eval()
            set_train_mode(model, regime)
            self.assertTrue(model.fc.training)
            self.assertEqual(model.layer4[0].bn1.training, regime != 'frozen')
            self.assertEqual(model.layer1[0].bn1.training, regime == 'scratch')
        wrong = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        with self.assertRaises(ValueError):
            validate_model(model, wrong, 'unfreeze')


@unittest.skipUnless((Path(__file__).parent / 'analysis.json').exists(), 'Потрібні завершені реальні запуски')
class ArtifactTests(unittest.TestCase):
    """Пошкодження моделюються в пам'яті; реальні артефакти не змінюються."""

    def reject_before_test(self, mutate, message):
        import analyze
        root = Path(__file__).parent

        def corrupted_read(path):
            value = read_json(path)
            if path.name == 'run.json' and path.parent.name == 'scratch_seed1':
                value = deepcopy(value)
                mutate(value)
            return value

        with patch.object(sys, 'argv', ['analyze.py', '--data-root', str(root / 'data')]), \
                patch('analyze.read_json', side_effect=corrupted_read), \
                patch('analyze.IntelDataset') as dataset:
            with self.assertRaisesRegex(ValueError, message):
                analyze.main()
            dataset.assert_not_called()

    def test_split_hash_mismatch_stops_before_test(self):
        self.reject_before_test(lambda r: r.update(split_sha256='0' * 64), 'SHA-256')

    def test_wrong_validation_order_stops_before_test(self):
        def mutate(run):
            files = run['validation']['files']
            files[0], files[1] = files[1], files[0]
        self.reject_before_test(mutate, 'порядок validation')

    def test_f1_mismatch_stops_before_test(self):
        def mutate(run):
            run['history']['validation_macro_f1'][-1] += 0.01
        self.reject_before_test(mutate, 'Macro-F1')

    def test_wrong_checkpoint_stops_before_test(self):
        import analyze
        root = Path(__file__).parent
        original_sha256 = analyze.sha256
        with patch.object(sys, 'argv', ['analyze.py', '--data-root', str(root / 'data')]), \
                patch('analyze.sha256', side_effect=lambda p: '0' * 64 if p.name == 'lab3_model.pt' else original_sha256(p)), \
                patch('analyze.IntelDataset') as dataset:
            with self.assertRaisesRegex(ValueError, 'вагами вибраного запуску'):
                analyze.main()
            dataset.assert_not_called()


if __name__ == '__main__':
    unittest.main()
