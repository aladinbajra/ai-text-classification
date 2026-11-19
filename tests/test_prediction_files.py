from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from scripts.predict import TextClassifier


class TestPredictionFiles(unittest.TestCase):
    def make_classifier(self):
        classifier = TextClassifier()
        classifier.predict_batch = Mock(return_value=(np.array(["ham"]), np.array([[0.9, 0.1]])))
        return classifier

    def test_default_output_never_overwrites_input_and_accepts_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ["messages.csv", "messages.CSV", "messages.txt"]:
                with self.subTest(name=name):
                    path = Path(directory) / name
                    pd.DataFrame({"text": ["hello"]}).to_csv(path, index=False)
                    original = path.read_bytes()
                    self.make_classifier().predict_from_file(path)
                    self.assertEqual(path.read_bytes(), original)
                    output = pd.read_csv(path.with_name("messages_predictions.csv"))
                    self.assertEqual(output["predicted_class"].tolist(), ["ham"])

    def test_explicit_same_output_is_rejected_before_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "messages.csv"
            pd.DataFrame({"text": ["hello"]}).to_csv(path, index=False)
            classifier = self.make_classifier()
            with self.assertRaisesRegex(ValueError, "differ"):
                classifier.predict_from_file(path, path)
            classifier.predict_batch.assert_not_called()
            self.assertEqual(pd.read_csv(path).columns.tolist(), ["text"])

    def test_direct_script_runs_without_package_import_errors(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "scripts/predict.py"], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_module_imports_do_not_download_nltk_data(self):
        root = Path(__file__).resolve().parents[1]
        code = "from unittest.mock import patch; p = patch('nltk.download', side_effect=AssertionError('network access')); p.start(); import scripts.preprocess, scripts.predict_message, scripts.bonus_features"
        result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
