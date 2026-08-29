"""
Unit tests for evaluation metrics and 5-category error classification engine.
"""

import json
import unittest
from src.evaluator import classify_prediction_error, JSONEvaluator, levenshtein_ratio

class TestJSONEvaluator(unittest.TestCase):
    def setUp(self):
        self.ground_truth = {
            "invoice_id": "INV-2024-1001",
            "issue_date": "2024-05-14",
            "vendor_name": "Acme Logistics Inc.",
            "tax_id": "US-12345678",
            "line_items": [
                {
                    "description": "Server Rack",
                    "quantity": 1,
                    "unit_price": 1000.0,
                    "total_price": 1000.0
                }
            ],
            "subtotal": 1000.0,
            "tax_amount": 80.0,
            "total_amount": 1080.0,
            "payment_status": "PAID"
        }
        self.evaluator = JSONEvaluator()

    def test_exact_match(self):
        pred = json.dumps(self.ground_truth)
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "NONE")

    def test_json_syntax_error(self):
        pred = "{ invoice_id: 'INV-2024-1001', unclosed_bracket: "
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "JSON_SYNTAX_ERROR")

    def test_schema_mismatch_error(self):
        pred_dict = self.ground_truth.copy()
        del pred_dict["payment_status"]
        pred = json.dumps(pred_dict)
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "SCHEMA_MISMATCH_ERROR")

    def test_type_mismatch_error(self):
        pred_dict = self.ground_truth.copy()
        pred_dict["subtotal"] = "1000.00"  # String instead of float
        pred = json.dumps(pred_dict)
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "TYPE_MISMATCH_ERROR")

    def test_format_mismatch_error(self):
        pred_dict = self.ground_truth.copy()
        pred_dict["issue_date"] = "14/05/2024"  # Non-ISO format
        pred = json.dumps(pred_dict)
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "FORMAT_MISMATCH_ERROR")

    def test_value_extraction_error(self):
        pred_dict = self.ground_truth.copy()
        pred_dict["vendor_name"] = "Wrong Vendor LLC"
        pred = json.dumps(pred_dict)
        err_cat, _ = classify_prediction_error(pred, self.ground_truth)
        self.assertEqual(err_cat, "VALUE_EXTRACTION_ERROR")

    def test_levenshtein_ratio(self):
        sim = levenshtein_ratio("Acme Logistics", "Acme Logistics Inc.")
        self.assertGreater(sim, 0.7)

    def test_evaluate_dataset(self):
        predictions = [
            json.dumps(self.ground_truth),
            "{ invalid json ",
            json.dumps({**self.ground_truth, "subtotal": "invalid_type"})
        ]
        gts = [self.ground_truth, self.ground_truth, self.ground_truth]
        results = self.evaluator.evaluate_dataset(predictions, gts)
        self.assertEqual(results["num_samples"], 3)
        self.assertAlmostEqual(results["json_syntax_validity_rate"], 2/3, places=2)

if __name__ == "__main__":
    unittest.main()
