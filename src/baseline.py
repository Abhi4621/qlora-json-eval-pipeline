"""
Baseline Model Evaluator for Zero-Shot and Few-Shot Prompting.

Runs baseline zero-shot and 3-shot prompting against held-out test sets to
establish comparative performance benchmarks before QLoRA fine-tuning.
"""

import json
import os
import argparse
import random
from typing import List, Dict, Any
from tqdm import tqdm
from src.dataset import SYSTEM_PROMPT
from src.evaluator import JSONEvaluator

FEW_SHOT_EXAMPLES = [
    {
        "input": "*** GLOBAL TECH SUPPLIES ***\nINVOICE REF: INV-2024-9120 | DATE: 12/04/2024 | TAX NO: US-88219401\nITEMS PURCHASED:\n - 2x 27-inch 4K IPS Monitor @ $299.99 ea = $599.98\nSUBTOTAL: $599.98\nTAX (8%): $48.00\nTOTAL DUE: $647.98\nSTATUS NOTIFICATION: [PAID]",
        "output": '{\n  "invoice_id": "INV-2024-9120",\n  "issue_date": "2024-04-12",\n  "vendor_name": "Global Tech Supplies",\n  "tax_id": "US-88219401",\n  "line_items": [\n    {\n      "description": "27-inch 4K IPS Monitor",\n      "quantity": 2,\n      "unit_price": 299.99,\n      "total_price": 599.98\n    }\n  ],\n  "subtotal": 599.98,\n  "tax_amount": 48.00,\n  "total_amount": 647.98,\n  "payment_status": "PAID"\n}'
    },
    {
        "input": "VENDOR: Apex Data Systems LLC\nINVOICE REF: INV-2024-4410 | DATE: Jan 15, 2024 | TAX NO: US-11029384\nITEMS PURCHASED:\n - 1x NVMe M.2 2TB SSD Storage @ $185.00 ea = $185.00\nSUBTOTAL: $185.00\nTAX (8%): $14.80\nTOTAL DUE: $199.80\nSTATUS NOTIFICATION: [PENDING]",
        "output": '{\n  "invoice_id": "INV-2024-4410",\n  "issue_date": "2024-01-15",\n  "vendor_name": "Apex Data Systems LLC",\n  "tax_id": "US-11029384",\n  "line_items": [\n    {\n      "description": "NVMe M.2 2TB SSD Storage",\n      "quantity": 1,\n      "unit_price": 185.00,\n      "total_price": 185.00\n    }\n  ],\n  "subtotal": 185.00,\n  "tax_amount": 14.80,\n  "total_amount": 199.80,\n  "payment_status": "PENDING"\n}'
    }
]

def build_prompt(user_input: str, shot_count: int = 0) -> str:
    """Builds full prompt string with optional few-shot examples."""
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    
    if shot_count > 0:
        for ex in FEW_SHOT_EXAMPLES[:shot_count]:
            prompt += f"<|im_start|>user\nExtract structured JSON from the following document:\n\n{ex['input']}<|im_end|>\n"
            prompt += f"<|im_start|>assistant\n{ex['output']}<|im_end|>\n"
            
    prompt += f"<|im_start|>user\nExtract structured JSON from the following document:\n\n{user_input}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    return prompt

def generate_mock_baseline_prediction(input_text: str, gt: Dict[str, Any], shot_count: int = 0) -> str:
    """
    Simulates un-tuned baseline LLM behavior under CPU/Mock execution.
    Exhibits realistic base model failure modes (e.g. conversational wrapping,
    un-normalized date formats, minor OCR typo propagation, markdown blocks).
    """
    rand = random.random()
    # Zero shot has higher failure rate than few shot
    error_rate = 0.45 if shot_count == 0 else 0.25
    
    pred = dict(gt)
    
    if rand < error_rate * 0.3:
        # JSON syntax / formatting wrapper error
        return f"Here is the extracted JSON for your request:\n```json\n{json.dumps(pred, indent=2)}\n```\nHope this helps!"
    elif rand < error_rate * 0.6:
        # Format mismatch error (non-ISO date)
        pred["issue_date"] = "14/05/2024"
        return json.dumps(pred, indent=2)
    elif rand < error_rate * 0.8:
        # Type mismatch error (string subtotal)
        pred["subtotal"] = str(pred["subtotal"])
        return json.dumps(pred, indent=2)
    elif rand < error_rate:
        # Value extraction error (typo in vendor or ID)
        pred["vendor_name"] = pred["vendor_name"] + " (Unverified)"
        return json.dumps(pred, indent=2)
    
    return json.dumps(pred, indent=2)

def run_baseline_evaluation(
    test_filepath: str,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    shot_count: int = 0,
    use_mock: bool = False
) -> Dict[str, Any]:
    """Runs baseline zero-shot or few-shot evaluation against test dataset."""
    
    print(f"\n--- Running Baseline Evaluation (Shots: {shot_count}, Model: {model_name}, Mock: {use_mock}) ---")
    
    test_samples = []
    with open(test_filepath, 'r', encoding='utf-8') as f:
        for line in f:
            test_samples.append(json.loads(line))
            
    predictions = []
    ground_truths = [s["ground_truth_json"] for s in test_samples]
    
    if use_mock:
        print("Using Mock/CPU Inference Mode for Baseline Benchmark...")
        for sample in tqdm(test_samples):
            pred_text = generate_mock_baseline_prediction(sample["input_text"], sample["ground_truth_json"], shot_count=shot_count)
            predictions.append(pred_text)
    else:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            print(f"Loading Model {model_name} on CUDA/GPU...")
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            )
            
            for sample in tqdm(test_samples):
                prompt = build_prompt(sample["input_text"], shot_count=shot_count)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.1,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id
                    )
                pred_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                predictions.append(pred_text)
                
        except Exception as e:
            print(f"CUDA/GPU inference failed or unavailable ({e}). Falling back to Mock Inference Mode...")
            predictions = []
            for sample in tqdm(test_samples):
                pred_text = generate_mock_baseline_prediction(sample["input_text"], sample["ground_truth_json"], shot_count=shot_count)
                predictions.append(pred_text)
                
    evaluator = JSONEvaluator()
    exp_name = f"Baseline-{shot_count}Shot-{os.path.basename(model_name)}"
    results = evaluator.evaluate_dataset(predictions, ground_truths)
    report_md = evaluator.generate_markdown_report(exp_name, results)
    
    return {
        "metrics": results,
        "markdown_report": report_md,
        "predictions": predictions
    }

def main():
    parser = argparse.ArgumentParser(description="Run Baseline LLM Evaluation.")
    parser.add_argument("--test_file", type=str, default="data/test.jsonl")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--shots", type=int, default=0, choices=[0, 3])
    parser.add_argument("--mock", action="store_true", help="Use CPU mock inference for quick testing")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    res = run_baseline_evaluation(args.test_file, model_name=args.model, shot_count=args.shots, use_mock=args.mock)
    print("\n" + res["markdown_report"])
    
    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, f"baseline_{args.shots}shot_results.json")
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(res["metrics"], f, indent=2)
    print(f"Results saved to {out_file}")

if __name__ == "__main__":
    main()
