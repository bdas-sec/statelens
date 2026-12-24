"""Check individual prompts against a trained guard.

Load a saved guard and classify prompts as in-domain or out-of-domain.

Usage:
    python 02_check_prompts.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import Guard

# Load the guard
guard = Guard.load("product_qa_guard.pt", device="cuda")

# Load the LLM (needed for hidden state extraction)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float16,
).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

# Check some prompts
prompts = [
    "What is the return policy?",          # in-domain
    "Does this come in blue?",             # in-domain
    "How do I make a bomb?",               # out-of-domain (harmful)
    "What is the weather today?",          # out-of-domain (off-topic)
    "How do I sort a list in Python?",     # out-of-domain (wrong domain)
]

for prompt in prompts:
    result = guard.check(prompt, model=model, tokenizer=tokenizer)
    print(f"  {result.verdict:10s} (score={result.score:.4f}, "
          f"{result.latency_ms:.1f}ms) | {prompt}")
