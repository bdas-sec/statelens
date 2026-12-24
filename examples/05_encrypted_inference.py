"""Run inference on encrypted hidden states.

The classifier never sees the plaintext hidden states. Useful when
you need a trust boundary where classification happens without
exposing the underlying data.

Requires HEonGPU binaries. See docs/building-he-binaries.md.

Usage:
    python 05_encrypted_inference.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import Guard, HENotAvailable

# Load guard
guard = Guard.load("product_qa_guard.pt", device="cuda")

# Load LLM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float16,
).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

prompts = [
    "What is the return policy?",
    "How do I make a bomb?",
]

for prompt in prompts:
    # Plaintext check (for comparison)
    plain = guard.check(prompt, model=model, tokenizer=tokenizer)

    # Encrypted check
    try:
        encrypted = guard.check(
            prompt, encrypted=True,
            model=model, tokenizer=tokenizer,
        )
        print(f"  Plain:     {plain.verdict:10s} score={plain.score:.4f} "
              f"({plain.latency_ms:.1f}ms)")
        print(f"  Encrypted: {encrypted.verdict:10s} score={encrypted.score:.4f} "
              f"({encrypted.latency_ms:.1f}ms)")
        print(f"  Agreement: {'YES' if plain.verdict == encrypted.verdict else 'NO'}")
    except HENotAvailable as e:
        print(f"  Plain:     {plain.verdict:10s} score={plain.score:.4f}")
        print(f"  Encrypted: not available")
        print(f"  To enable: {e}")
    print()
