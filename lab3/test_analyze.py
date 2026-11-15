"""Звіт аудиту, контекст помилок і межі режиму --audit-only."""

import io
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import analyze
from metrics import select_run
from model import RUNS


class AuditReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent
        self.scores = dict(zip(RUNS, [0.4, 0.9, 0.7, 0.8, 0.85, 0.85, 0.85]))
        self.runs = [{"regime": regime, "seed": seed, "training": {"selection_epoch": 8}}
                     for regime, seed in RUNS]
        self.selected = select_run(self.scores)

    def fake_audit(self, output, rows, audit):
        # Ці тести ізолюють виведення та керування потоком від перевірок артефактів.
        for name in ("SHA-256", "Журнали", "Епохи", "Validation-логіти",
                     "Перерахунок macro-F1", "Вибір моделі"):
            audit.results[name] = "результат перевірки"
        return self.runs, self.scores, self.selected

    def mock_audit_inputs(self, stack, flags):
        stack.enter_context(patch.object(sys, "argv", ["analyze.py", "--data-root", "unused",
                                                        "--output-dir", str(self.root), *flags]))
        stack.enter_context(patch("analyze.configure_runtime"))
        stack.enter_context(patch("analyze.read_split", return_value=[]))
        stack.enter_context(patch("analyze.audit_runs", side_effect=self.fake_audit))
        split = {"cells": {}, "totals": {}, "disjoint": True, "all_files_exist": True}
        stack.enter_context(patch("analyze.validate_split", return_value=split))
        stack.enter_context(patch("analyze.read_json", return_value={"split": split}))
        checkpoint = {"regime": self.selected[0], "seed": self.selected[1],
                      "classes": list(analyze.CLASSES), "img_size": 160, "state_dict": {}}
        stack.enter_context(patch("analyze.load_checkpoint", return_value=(Mock(), checkpoint)))

    def test_audit_only_reports_computed_values_without_test_or_writes(self):
        for flags in (("--audit-only",), ("--audit-only", "--verbose"),
                      ("--audit-only", "--write-report"), ("--audit-only", "--verbose", "--write-report")):
            with self.subTest(flags=flags), ExitStack() as stack:
                self.mock_audit_inputs(stack, flags)
                forbidden = [stack.enter_context(patch(target, side_effect=AssertionError(target)))
                             for target in ("analyze.IntelDataset", "analyze.make_loader", "analyze.predict",
                                            "analyze.write_json", "analyze.training_curves", "analyze.confusion_figure",
                                            "analyze.error_figure", "report.write_report", "PIL.Image.open",
                                            "torch.optim.AdamW.step")]
                stdout = stack.enter_context(redirect_stdout(io.StringIO()))
                analyze.main()
                text = stdout.getvalue()
                for mock in forbidden:
                    mock.assert_not_called()
                for (regime, seed), score in self.scores.items():
                    self.assertIn(f"{regime:<10} {seed:>4} {score:>12.9f}", text)
                self.assertIn("frozen     0.800000000", text)
                self.assertIn("unfreeze   0.850000000", text)
                self.assertIn("Обрано: unfreeze, seed=1", text)
                self.assertIn(str(self.root / "lab3_model.pt"), text)
                self.assertEqual("структура CSV" in text, "--verbose" in flags)

    def test_write_report_remains_explicit_in_full_analysis(self):
        for write_report in (False, True):
            with self.subTest(write_report=write_report), ExitStack() as stack:
                self.mock_audit_inputs(stack, ["--write-report"] if write_report else [])
                stack.enter_context(redirect_stdout(io.StringIO()))
                stack.enter_context(patch("analyze.IntelDataset"))
                stack.enter_context(patch("analyze.make_loader"))
                stack.enter_context(patch("analyze.predict", return_value=(
                    np.zeros((1502, 6), dtype=np.float32), np.zeros(1502, dtype=np.int64))))
                stack.enter_context(patch("analyze.sha256", return_value="0" * 64))
                writer = stack.enter_context(patch("analyze.write_json"))
                for target in ("analyze.training_curves", "analyze.confusion_figure", "analyze.error_figure"):
                    stack.enter_context(patch(target))
                report_writer = stack.enter_context(patch("report.write_report"))
                analyze.main()
                writer.assert_called_once()
                self.assertEqual(report_writer.call_count, int(write_report))

    def test_failure_names_exact_field_and_preserves_full_hashes(self):
        audit = analyze.AuditReport()
        path = Path("runs/frozen_seed2/run.json")
        expected, actual = "a" * 64, "b" * 64
        with self.assertRaises(analyze.AuditError) as error:
            with audit.artifact(path, "Читання журналу"):
                audit.check(False, "SHA-256", expected={"hashes": [expected]}, actual={"hashes": [actual]})
        message = str(error.exception)
        for fragment in (str(path), "SHA-256", "hashes[0]", expected, actual, "очікуване", "фактичне"):
            self.assertIn(fragment, message)


@unittest.skipUnless((Path(__file__).parent / "analysis.json").exists(), "Потрібні завершені реальні запуски")
class ArtifactDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        analyze.configure_runtime()
        cls.root = Path(__file__).resolve().parent
        cls.rows = analyze.read_split(cls.root / "split.csv")

    def test_bad_config_and_missing_fields_identify_run_json(self):
        read_json = analyze.read_json
        for change, fragments in ((lambda r: r["training"].update(epochs=9), ("epochs", "8", "9")),
                                  (lambda r: r.pop("optimizer"), ("optimizer", "відсутнє"))):
            def corrupted(path):
                run = read_json(path)
                if path.name == "run.json" and path.parent.name == "frozen_seed2":
                    change(run)
                return run

            with self.subTest(fragments=fragments), patch("analyze.read_json", side_effect=corrupted):
                with self.assertRaises(analyze.AuditError) as error:
                    analyze.audit_runs(self.root, self.rows)
                message = str(error.exception)
                for fragment in ("frozen_seed2", "run.json", "перевірка", "очікуване", "фактичне", *fragments):
                    self.assertIn(fragment, message)

    def test_wrong_shape_identifies_array_and_both_dimensions(self):
        with patch("analyze.np.load", return_value=np.zeros((1497, 6), dtype=np.float32)):
            with self.assertRaises(analyze.AuditError) as error:
                analyze.audit_runs(self.root, self.rows)
        message = str(error.exception)
        for fragment in ("scratch_seed1", "val_logits.npy", "shape[0]", "1498", "1497"):
            self.assertIn(fragment, message)

    def test_nonfinite_logits_identify_file_and_failed_property(self):
        with patch("analyze.np.load", return_value=np.full((1498, 6), np.nan, dtype=np.float32)):
            with self.assertRaises(analyze.AuditError) as error:
                analyze.audit_runs(self.root, self.rows)
        for fragment in ("val_logits.npy", "Macro-F1", "очікуване", "фактичне", "скінченність=False"):
            self.assertIn(fragment, str(error.exception))

    def test_real_audit_modes_report_the_same_results_without_side_effects(self):
        summaries = []
        for verbose in (False, True):
            with self.subTest(verbose=verbose), ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["analyze.py", "--data-root", str(self.root / "data"),
                                                               "--audit-only", *(["--verbose"] if verbose else [])]))
                for target in ("analyze.IntelDataset", "analyze.predict", "PIL.Image.open", "analyze.write_json",
                               "report.write_report", "torch.optim.AdamW.step"):
                    stack.enter_context(patch(target, side_effect=AssertionError(target)))
                stdout = stack.enter_context(redirect_stdout(io.StringIO()))
                analyze.main()
                text = stdout.getvalue()
                summaries.append(text[text.index("Аудит пройдено."):])
                if verbose:
                    self.assertIn(analyze.sha256(self.root / "lab3_model.pt"), text)
                    self.assertIn("abs_tol=1e-12", text)
                    self.assertIn("параметри експерименту", text)
                    self.assertIn("розміри масивів", text)
        self.assertEqual(*summaries)

    def test_invalid_json_and_missing_file_keep_path_and_check(self):
        from json import JSONDecodeError
        for failure in (JSONDecodeError("Некоректний JSON", "{", 1), FileNotFoundError("Файл відсутній")):
            with self.subTest(failure=type(failure)), patch("analyze.read_json", side_effect=failure):
                with self.assertRaises(analyze.AuditError) as error:
                    analyze.audit_runs(self.root, self.rows)
                self.assertIn(str(self.root / "runs/scratch_seed1/run.json"), str(error.exception))
                self.assertIn("Читання JSON журналу", str(error.exception))

    def test_checkpoint_failure_never_prints_success_or_opens_test(self):
        for verbose in (False, True):
            with self.subTest(verbose=verbose), ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["analyze.py", "--data-root", str(self.root / "data"),
                                                               "--audit-only", *(["--verbose"] if verbose else [])]))
                stack.enter_context(patch("analyze.load_checkpoint", side_effect=RuntimeError("state_dict: fc.weight")))
                dataset = stack.enter_context(patch("analyze.IntelDataset"))
                stdout = stack.enter_context(redirect_stdout(io.StringIO()))
                with self.assertRaises(analyze.AuditError) as error:
                    analyze.main()
                self.assertIn(str(self.root / "lab3_model.pt"), str(error.exception))
                self.assertIn("цілісність checkpoint", str(error.exception))
                self.assertNotIn("Аудит пройдено.", stdout.getvalue())
                dataset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
