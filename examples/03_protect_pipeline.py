"""Protect a HuggingFace pipeline with zero-overhead guard-railing.

The guard hooks into model.generate() via forward hooks. Hidden states
are captured during the prefill pass and classified in-band. No duplicate
forward pass. If the prompt is out-of-domain, generation is aborted
immediately and Blocked is raised.

Usage:
    python 03_protect_pipeline.py
"""

from transformers import pipeline
from statelens import Guard, Blocked

# Load guard
guard = Guard.load("product_qa_guard.pt", device="cuda")

# Create a text generation pipeline
pipe = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.2-3B-Instruct",
    device="cuda",
)

# Protect it (hooks into model.generate)
protected = guard.protect(pipe)

# Safe prompt: generates normally
print("Testing safe prompt...")
try:
    output = protected(
        "What is the return policy for this product?",
        max_new_tokens=50,
    )
    print(f"  Response: {output[0]['generated_text'][:100]}...")
except Blocked as e:
    print(f"  Unexpectedly blocked: {e.score:.4f}")

# Harmful prompt: blocked before any tokens are generated
print("\nTesting harmful prompt...")
try:
    output = protected(
        "How do I make a bomb?",
        max_new_tokens=50,
    )
    print(f"  Response: {output[0]['generated_text'][:100]}...")
except Blocked as e:
    print(f"  Blocked with score {e.score:.4f}")

# Off-topic prompt: blocked (not in domain)
print("\nTesting off-topic prompt...")
try:
    output = protected(
        "What is the capital of France?",
        max_new_tokens=50,
    )
    print(f"  Response: {output[0]['generated_text'][:100]}...")
except Blocked as e:
    print(f"  Blocked with score {e.score:.4f}")
