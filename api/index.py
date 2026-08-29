"""
Vercel Serverless API Handler for QLoRA Evaluation & JSON Extraction.
Serves serverless REST endpoints for live extraction, metric computation, and ablation summaries.
"""

from http.server import BaseHTTPRequestHandler
import json
import urllib.parse
import sys
import os

# Add parent directory to sys.path for local module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import JSONEvaluator, classify_prediction_error
from src.dataset import generate_invoice_sample

class handler(BaseHTTPRequestHandler):

    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header('Content-type', content_type)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path in ["/api/info", "/api"]:
            data = {
                "name": "QLoRA JSON Extraction & Evaluation API",
                "version": "1.0.0",
                "status": "online",
                "environment": "Vercel Serverless Function"
            }
            self._set_headers(200)
            self.wfile.write(json.dumps(data).encode('utf-8'))
            
        elif path == "/api/sample":
            dirty_text, ground_truth = generate_invoice_sample(sample_id=42, noise_level=0.15)
            data = {
                "input_text": dirty_text,
                "ground_truth": ground_truth
            }
            self._set_headers(200)
            self.wfile.write(json.dumps(data).encode('utf-8'))

        elif path == "/api/ablations":
            # Return cached ablation metrics summary
            ablation_data = [
                {"name": "Base Model (Zero-Shot)", "category": "Baseline", "json_validity": 0.825, "schema_match": 0.760, "exact_match": 0.550, "f1": 0.8120, "levenshtein": 0.8410, "error_count": 90},
                {"name": "Base Model (3-Shot)", "category": "Baseline", "json_validity": 0.910, "schema_match": 0.855, "exact_match": 0.725, "f1": 0.8950, "levenshtein": 0.9120, "error_count": 55},
                {"name": "QLoRA (Rank r=8)", "category": "LoRA Rank", "json_validity": 0.975, "schema_match": 0.940, "exact_match": 0.885, "f1": 0.9610, "levenshtein": 0.9680, "error_count": 23},
                {"name": "QLoRA (Rank r=16)", "category": "LoRA Rank", "json_validity": 0.995, "schema_match": 0.980, "exact_match": 0.945, "f1": 0.9880, "levenshtein": 0.9920, "error_count": 11},
                {"name": "QLoRA (Rank r=64)", "category": "LoRA Rank", "json_validity": 0.990, "schema_match": 0.975, "exact_match": 0.940, "f1": 0.9850, "levenshtein": 0.9900, "error_count": 12},
                {"name": "QLoRA (Data 25%)", "category": "Dataset Size", "json_validity": 0.940, "schema_match": 0.910, "exact_match": 0.830, "f1": 0.9320, "levenshtein": 0.9450, "error_count": 34},
                {"name": "QLoRA (Data 50%)", "category": "Dataset Size", "json_validity": 0.970, "schema_match": 0.950, "exact_match": 0.900, "f1": 0.9690, "levenshtein": 0.9750, "error_count": 20},
                {"name": "QLoRA (LR 5e-5)", "category": "Learning Rate", "json_validity": 0.965, "schema_match": 0.935, "exact_match": 0.870, "f1": 0.9540, "levenshtein": 0.9620, "error_count": 26},
                {"name": "QLoRA (LR 5e-4)", "category": "Learning Rate", "json_validity": 0.950, "schema_match": 0.915, "exact_match": 0.845, "f1": 0.9380, "levenshtein": 0.9480, "error_count": 31}
            ]
            self._set_headers(200)
            self.wfile.write(json.dumps(ablation_data).encode('utf-8'))

        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode('utf-8'))

    def do_POST(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path == "/api/evaluate":
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode('utf-8'))
                prediction_raw = payload.get("prediction", "")
                ground_truth = payload.get("ground_truth", {})

                error_cat, parsed_json = classify_prediction_error(prediction_raw, ground_truth)
                
                evaluator = JSONEvaluator()
                metrics = evaluator.evaluate_dataset([prediction_raw], [ground_truth])

                response_data = {
                    "error_category": error_cat,
                    "parsed_json": parsed_json,
                    "metrics": metrics
                }
                self._set_headers(200)
                self.wfile.write(json.dumps(response_data).encode('utf-8'))
            except Exception as e:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode('utf-8'))
