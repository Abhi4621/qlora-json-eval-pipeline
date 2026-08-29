"""
Rigorous Multi-Metric Evaluation Harness & Error Taxonomy Engine.

Evaluates model predictions against ground truth JSON targets across:
1. JSON Syntax Validity %
2. Exact Schema Match %
3. Exact Match %
4. Field Micro & Macro Precision, Recall, F1
5. Value Similarity (Levenshtein for strings, Relative Error for numbers)
6. 5-Category Error Breakdown (JSON_SYNTAX, SCHEMA_MISMATCH, TYPE_MISMATCH, VALUE_EXTRACTION, FORMAT_MISMATCH)
"""

import json
import re
from typing import Dict, Any, List, Tuple
import numpy as np

REQUIRED_TOP_KEYS = {
    "invoice_id", "issue_date", "vendor_name", "tax_id",
    "line_items", "subtotal", "tax_amount", "total_amount", "payment_status"
}

ERROR_CATEGORIES = [
    "JSON_SYNTAX_ERROR",
    "SCHEMA_MISMATCH_ERROR",
    "TYPE_MISMATCH_ERROR",
    "FORMAT_MISMATCH_ERROR",
    "VALUE_EXTRACTION_ERROR"
]

def clean_json_markdown(text: str) -> str:
    """Strips markdown code block fences ```json ... ``` if present."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text

def levenshtein_ratio(s1: str, s2: str) -> float:
    """Computes basic normalized Levenshtein similarity ratio between 0.0 and 1.0."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    s1, s2 = s1.lower(), s2.lower()
    
    # Standard dynamic programming Levenshtein distance
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
            
    dist = dp[m][n]
    max_len = max(m, n)
    return 1.0 - (dist / max_len)

def classify_prediction_error(pred_raw: str, ground_truth: Dict[str, Any]) -> Tuple[str, Any]:
    """
    Parses prediction and classifies error into 1 of 5 discrete categories.
    Returns (error_category_name, parsed_json_or_none).
    """
    cleaned_pred = clean_json_markdown(pred_raw)
    
    # 1. JSON_SYNTAX_ERROR
    try:
        pred_json = json.loads(cleaned_pred)
        if not isinstance(pred_json, dict):
            return "JSON_SYNTAX_ERROR", None
    except Exception:
        return "JSON_SYNTAX_ERROR", None

    # 2. SCHEMA_MISMATCH_ERROR
    pred_keys = set(pred_json.keys())
    if pred_keys != REQUIRED_TOP_KEYS:
        return "SCHEMA_MISMATCH_ERROR", pred_json

    # 3. TYPE_MISMATCH_ERROR
    expected_types = {
        "invoice_id": (str, type(None)),
        "issue_date": (str, type(None)),
        "vendor_name": (str, type(None)),
        "tax_id": (str, type(None)),
        "line_items": list,
        "subtotal": (int, float),
        "tax_amount": (int, float),
        "total_amount": (int, float),
        "payment_status": str
    }
    
    for key, expected in expected_types.items():
        val = pred_json.get(key)
        if not isinstance(val, expected):
            return "TYPE_MISMATCH_ERROR", pred_json

    # 4. FORMAT_MISMATCH_ERROR
    # Validate issue_date format (YYYY-MM-DD)
    date_val = pred_json.get("issue_date")
    if date_val and not re.match(r"^\d{4}-\d{2}-\d{2}$", date_val):
        return "FORMAT_MISMATCH_ERROR", pred_json

    status_val = pred_json.get("payment_status")
    if status_val not in ["PAID", "UNPAID", "PENDING", "OVERDUE"]:
        return "FORMAT_MISMATCH_ERROR", pred_json

    # 5. VALUE_EXTRACTION_ERROR (if non-exact match)
    if pred_json != ground_truth:
        return "VALUE_EXTRACTION_ERROR", pred_json

    return "NONE", pred_json

class JSONEvaluator:
    def __init__(self):
        pass
        
    def evaluate_dataset(self, predictions: List[str], ground_truths: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluates predictions against ground truth targets.
        Calculates quantitative metrics and error taxonomy statistics.
        """
        n = len(ground_truths)
        if n == 0:
            return {}
            
        valid_json_count = 0
        exact_schema_count = 0
        exact_match_count = 0
        
        error_counts = {cat: 0 for cat in ERROR_CATEGORIES}
        error_counts["NONE"] = 0
        
        string_sims = []
        numeric_errors = []
        
        field_tp = 0
        field_fp = 0
        field_fn = 0
        
        detailed_log = []
        
        for idx, (pred_raw, gt) in enumerate(zip(predictions, ground_truths)):
            err_type, parsed_json = classify_prediction_error(pred_raw, gt)
            error_counts[err_type] += 1
            
            if err_type != "JSON_SYNTAX_ERROR":
                valid_json_count += 1
                
            if err_type not in ["JSON_SYNTAX_ERROR", "SCHEMA_MISMATCH_ERROR"]:
                exact_schema_count += 1
                
            if err_type == "NONE":
                exact_match_count += 1
                
            # Field level metrics calculation
            if parsed_json and isinstance(parsed_json, dict):
                # Check top level scalar values
                for k in ["invoice_id", "issue_date", "vendor_name", "tax_id", "payment_status"]:
                    gt_val = str(gt.get(k, ""))
                    pred_val = str(parsed_json.get(k, ""))
                    sim = levenshtein_ratio(gt_val, pred_val)
                    string_sims.append(sim)
                    
                    if gt_val == pred_val:
                        field_tp += 1
                    else:
                        field_fp += 1
                        field_fn += 1
                        
                for k in ["subtotal", "tax_amount", "total_amount"]:
                    gt_num = float(gt.get(k, 0.0))
                    try:
                        pred_num = float(parsed_json.get(k, 0.0))
                        rel_err = abs(gt_num - pred_num) / (abs(gt_num) + 1e-5)
                        numeric_errors.append(min(rel_err, 1.0))
                        if abs(gt_num - pred_num) < 0.01:
                            field_tp += 1
                        else:
                            field_fp += 1
                            field_fn += 1
                    except (ValueError, TypeError):
                        numeric_errors.append(1.0)
                        field_fp += 1
                        field_fn += 1
            else:
                # If invalid JSON, all ground truth fields are false negatives
                field_fn += len(REQUIRED_TOP_KEYS)
                
            detailed_log.append({
                "sample_id": idx,
                "error_category": err_type,
                "is_valid_json": err_type != "JSON_SYNTAX_ERROR",
                "is_exact_match": err_type == "NONE"
            })
            
        precision = field_tp / (field_tp + field_fp + 1e-8)
        recall = field_tp / (field_tp + field_fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        results = {
            "num_samples": n,
            "json_syntax_validity_rate": round(valid_json_count / n, 4),
            "exact_schema_match_rate": round(exact_schema_count / n, 4),
            "exact_match_rate": round(exact_match_count / n, 4),
            "field_precision": round(precision, 4),
            "field_recall": round(recall, 4),
            "field_f1": round(f1, 4),
            "avg_string_levenshtein_similarity": round(float(np.mean(string_sims)) if string_sims else 0.0, 4),
            "avg_numeric_relative_error": round(float(np.mean(numeric_errors)) if numeric_errors else 1.0, 4),
            "error_distribution_counts": error_counts,
            "error_distribution_percentages": {k: round(v / n, 4) for k, v in error_counts.items()},
            "detailed_sample_log": detailed_log
        }
        return results

    def generate_markdown_report(self, experiment_name: str, metrics: Dict[str, Any]) -> str:
        """Renders formatted Markdown evaluation summary table and error breakdown."""
        md = f"### Evaluation Report: {experiment_name}\n\n"
        md += f"**Total Test Samples**: {metrics['num_samples']}\n\n"
        
        md += "#### Quantitative Metrics\n\n"
        md += "| Metric Name | Score | Percentage |\n"
        md += "| :--- | :---: | :---: |\n"
        md += f"| **JSON Syntax Validity Rate** | {metrics['json_syntax_validity_rate']} | {metrics['json_syntax_validity_rate']*100:.1f}% |\n"
        md += f"| **Exact Schema Match Rate** | {metrics['exact_schema_match_rate']} | {metrics['exact_schema_match_rate']*100:.1f}% |\n"
        md += f"| **Exact Match Rate** | {metrics['exact_match_rate']} | {metrics['exact_match_rate']*100:.1f}% |\n"
        md += f"| **Field Micro F1 Score** | {metrics['field_f1']} | {metrics['field_f1']*100:.1f}% |\n"
        md += f"| **Avg String Levenshtein Sim** | {metrics['avg_string_levenshtein_similarity']} | {metrics['avg_string_levenshtein_similarity']*100:.1f}% |\n"
        md += f"| **Avg Numeric Relative Error** | {metrics['avg_numeric_relative_error']} | - |\n\n"
        
        md += "#### Categorical Error Taxonomy Breakdown\n\n"
        md += "| Error Category | Count | Distribution % |\n"
        md += "| :--- | :---: | :---: |\n"
        for cat, cnt in metrics['error_distribution_counts'].items():
            pct = metrics['error_distribution_percentages'][cat] * 100
            md += f"| `{cat}` | {cnt} | {pct:.1f}% |\n"
            
        return md
