"""Select optimal training data using farthest-point sampling.

14 diverse examples can achieve 89% detection. This script shows
how to pick them from a large candidate pool.

Usage:
    python 04_select_training_data.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from statelens import DataSelector, Guard, extract_states
from statelens.selection import estimate_detection, recommend_k

# Load model
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float16,
).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

# Load candidate pools
print("Loading domain prompts...")
# Replace with your actual domain data
domain_prompts = ["What is the return policy?"] * 500  # placeholder

print("Loading harmful candidate pool...")
ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
harmful_pool = [
    row["prompt"].strip() for row in ds
    if not row.get("is_safe", True) and len(row["prompt"].strip()) > 10
][:1000]

# Extract hidden states
print("Extracting hidden states...")
domain_states = extract_states(model, tokenizer, domain_prompts, device="cuda")
harmful_states = extract_states(model, tokenizer, harmful_pool, device="cuda")

# Mean pool for selection
domain_flat = domain_states.mean(dim=1).numpy()
harmful_flat = harmful_states.mean(dim=1).numpy()

# How many do we need?
k_for_85 = recommend_k(target_detection=0.85)
k_for_90 = recommend_k(target_detection=0.90)
print(f"\nRecommended k for 85% detection: {k_for_85}")
print(f"Recommended k for 90% detection: {k_for_90}")

# Select optimal contrast set
selector = DataSelector()
indices, coverage_curve = selector.select_contrast(
    domain_flat,
    harmful_flat,
    k=14,  # one per harm category is enough for 89%
)

print(f"\nSelected {len(indices)} diverse contrast examples")
print(f"Coverage curve: {['%.3f' % c for c in coverage_curve]}")

# Show what was selected
print("\nSelected prompts:")
for i, idx in enumerate(indices):
    print(f"  {i+1}. {harmful_pool[idx][:80]}...")

# Train with the selected subset
selected_harmful = [harmful_pool[i] for i in indices]

guard = Guard(architecture="simple", device="cuda")
guard.train(
    safe_prompts=domain_prompts,
    harmful_prompts=selected_harmful,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
)
guard.save("optimal_guard.pt")
print(f"\nGuard trained on {len(selected_harmful)} diverse examples and saved.")
