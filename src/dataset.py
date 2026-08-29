"""
Dataset Generator & Prompt Formatter for Structured JSON Extraction.

Generates realistic messy business document receipts/invoices with controlled noise
(OCR typos, date variations, missing fields, variable spacing) and corresponding
ground truth JSON target schemas. Formats into ChatML format for SFT training.
"""

import json
import random
import os
import argparse
from typing import Dict, Any, List, Tuple
# Datasets library will be imported lazily if HuggingFace Dataset format is needed

# System prompt for structured JSON extraction
SYSTEM_PROMPT = """You are an expert document extraction AI. Your task is to extract key information from unstructured or noisy document text and format it into a strictly valid JSON object matching the requested schema.

Expected JSON Schema:
{
  "invoice_id": string or null,
  "issue_date": string (YYYY-MM-DD) or null,
  "vendor_name": string or null,
  "tax_id": string or null,
  "line_items": [
    {
      "description": string,
      "quantity": int,
      "unit_price": float,
      "total_price": float
    }
  ],
  "subtotal": float,
  "tax_amount": float,
  "total_amount": float,
  "payment_status": string ("PAID" | "UNPAID" | "PENDING" | "OVERDUE")
}

Do not include any conversational commentary or markdown wrapper outside the JSON object."""

VENDORS = [
  "Acme Logistics Inc.", "Apex Data Systems LLC", "Global Tech Supplies",
  "NexaCorp Solutions", "BlueWave Freight Ltd.", "Starlight Digital Corp",
  "Pinnacle Office Ware", "Vanguard Industrial Co.", "Omni Services Group"
]

ITEM_CATALOG = [
  ("Enterprise Cloud Server Rack", 1250.00),
  ("10G Ethernet Cable 50m", 45.50),
  ("NVMe M.2 2TB SSD Storage", 185.00),
  ("Smart UPS Power Backup 1500VA", 420.00),
  ("Ergonomic Mesh Workstation Chair", 310.00),
  ("27-inch 4K IPS Monitor", 299.99),
  ("Mechanical Keypad Terminal", 89.00),
  ("Cat6 Patch Cable Pack", 25.00),
  ("Industrial Thermal Printer", 650.00),
]

STATUSES = ["PAID", "UNPAID", "PENDING", "OVERDUE"]

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

def apply_ocr_noise(text: str, noise_level: float = 0.15) -> str:
    """Applies realistic OCR visual noise, typos, and symbol replacements."""
    if random.random() > noise_level:
        return text
    
    char_replacements = {
        'o': '0', 'O': '0', 'l': '1', 'I': '1', 'i': '1',
        'e': '3', 'E': '3', 'S': '$', 's': '5', 'a': '@'
    }
    
    words = text.split()
    noisy_words = []
    for word in words:
        if random.random() < 0.2 and len(word) > 2:
            idx = random.randint(0, len(word) - 1)
            char = word[idx]
            if char in char_replacements:
                word = word[:idx] + char_replacements[char] + word[idx+1:]
        noisy_words.append(word)
    return " ".join(noisy_words)

def generate_invoice_sample(sample_id: int, noise_level: float = 0.15) -> Tuple[str, Dict[str, Any]]:
    """Generates a single paired sample: dirty document text & ground truth target JSON."""
    
    inv_num = random.randint(1000, 9999)
    inv_id = f"INV-2024-{inv_num}"
    
    year = 2024
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    iso_date = f"{year}-{month:02d}-{day:02d}"
    
    vendor = random.choice(VENDORS)
    tax_id = f"US-{random.randint(10000000, 99999999)}"
    
    num_items = random.randint(1, 3)
    selected_items = random.sample(ITEM_CATALOG, num_items)
    
    line_items = []
    subtotal = 0.0
    for desc, unit_p in selected_items:
        qty = random.randint(1, 5)
        tot_p = round(qty * unit_p, 2)
        subtotal += tot_p
        line_items.append({
            "description": desc,
            "quantity": qty,
            "unit_price": unit_p,
            "total_price": tot_p
        })
        
    subtotal = round(subtotal, 2)
    tax_amount = round(subtotal * 0.08, 2)
    total_amount = round(subtotal + tax_amount, 2)
    status = random.choice(STATUSES)
    
    ground_truth = {
        "invoice_id": inv_id,
        "issue_date": iso_date,
        "vendor_name": vendor,
        "tax_id": tax_id,
        "line_items": line_items,
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
        "payment_status": status
    }
    
    # Construct messy input text with format variations & OCR noise
    date_format_choice = random.choice([1, 2, 3])
    if date_format_choice == 1:
        date_str = f"{MONTH_NAMES[month-1]} {day:02d}, {year}"
    elif date_format_choice == 2:
        date_str = f"{day:02d}/{month:02d}/{year}"
    else:
        date_str = iso_date
        
    lines = []
    if random.random() > 0.1:
        lines.append(f"*** {vendor.upper()} ***")
    else:
        lines.append(f"VENDOR: {vendor}")
        
    lines.append(f"INVOICE REF: {inv_id} | DATE: {date_str} | TAX NO: {tax_id}")
    lines.append("--------------------------------------------------")
    lines.append("ITEMS PURCHASED:")
    
    for item in line_items:
        lines.append(f" - {item['quantity']}x {item['description']} @ ${item['unit_price']:.2f} ea = ${item['total_price']:.2f}")
        
    lines.append("--------------------------------------------------")
    lines.append(f"SUBTOTAL: ${subtotal:.2f}")
    lines.append(f"TAX (8%): ${tax_amount:.2f}")
    lines.append(f"TOTAL DUE: ${total_amount:.2f}")
    lines.append(f"STATUS NOTIFICATION: [{status}]")
    
    # Add random noise header or footer
    if random.random() < 0.3:
        lines.insert(0, f"[SCAN LOG #{sample_id} - RAW OCR READOUT]")
    if random.random() < 0.3:
        lines.append("Thank you for your business! Direct inquiries to billing@domain.org")

    raw_text = "\n".join(lines)
    dirty_text = apply_ocr_noise(raw_text, noise_level=noise_level)
    
    return dirty_text, ground_truth

def format_chatml_example(user_input: str, target_json: Dict[str, Any]) -> Dict[str, Any]:
    """Formats prompt into standard ChatML conversation format for SFTTrainer."""
    target_json_str = json.dumps(target_json, indent=2)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract structured JSON from the following document:\n\n{user_input}"},
            {"role": "assistant", "content": target_json_str}
        ],
        "input_text": user_input,
        "ground_truth_json": target_json
    }

def generate_dataset(num_samples: int, noise_level: float = 0.15) -> List[Dict[str, Any]]:
    """Generates dataset of specified size."""
    dataset = []
    for i in range(num_samples):
        input_text, ground_truth = generate_invoice_sample(i, noise_level=noise_level)
        example = format_chatml_example(input_text, ground_truth)
        dataset.append(example)
    return dataset

def save_jsonl(data: List[Dict[str, Any]], filepath: str):
    """Saves dataset to JSONL file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    print(f"Saved {len(data)} samples to {filepath}")

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic JSON extraction dataset.")
    parser.add_argument("--out_dir", type=str, default="data", help="Output directory for datasets")
    parser.add_argument("--train_size", type=int, default=800, help="Number of training samples")
    parser.add_argument("--val_size", type=int, default=100, help="Number of validation samples")
    parser.add_argument("--test_size", type=int, default=200, help="Number of test samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    print("Generating synthetic datasets...")
    train_data = generate_dataset(args.train_size, noise_level=0.15)
    val_data = generate_dataset(args.val_size, noise_level=0.15)
    test_data = generate_dataset(args.test_size, noise_level=0.20)  # Higher noise on held-out test set

    save_jsonl(train_data, os.path.join(args.out_dir, "train.jsonl"))
    save_jsonl(val_data, os.path.join(args.out_dir, "val.jsonl"))
    save_jsonl(test_data, os.path.join(args.out_dir, "test.jsonl"))

if __name__ == "__main__":
    main()
