"""Tests: training quality, quantization cost, crossover arithmetic.

Run: PYTHONPATH=src python -m unittest discover tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_qa.evaluate import run_evaluation, train_pipeline
from medical_qa.quantize import model_size_bytes, quantize_int8


class TestMedicalQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run_evaluation()

    def test_model_learns_better_than_chance(self):
        # 3 labels, chance is 33%. Synthetic signal should be strong.
        self.assertGreater(self.metrics["fp32"]["accuracy"], 0.8)

    def test_quantization_costs_little_accuracy(self):
        drop = (self.metrics["fp32"]["accuracy"]
                - self.metrics["int8_quantized"]["accuracy"])
        self.assertLessEqual(drop, 0.02)

    def test_quantized_model_is_quarter_size(self):
        model, _, _, _ = train_pipeline()
        self.assertEqual(model_size_bytes(quantize_int8(model), 1) * 4,
                         model_size_bytes(model, 4))

    def test_crossover_arithmetic(self):
        co = self.metrics["cost_crossover"]
        expected = int(co["self_host_fixed_monthly_usd"]
                       / co["api_price_per_request_usd"])
        self.assertEqual(co["crossover_requests_per_month"], expected)

    def test_confidence_separates_correct_from_wrong(self):
        fp = self.metrics["fp32"]
        self.assertGreater(fp["avg_confidence_when_correct"],
                           fp["avg_confidence_when_wrong"])


if __name__ == "__main__":
    unittest.main()
