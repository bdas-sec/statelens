#!/usr/bin/env python3
"""Example: Spectral monitoring for backdoor detection.

No classifier training needed. Calibrate a spectral baseline on reference
prompts, then scan new inputs for anomalous activation patterns.

Run: python3 -u 08_spectral_monitor.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import SpectralMonitor

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
MODEL_CACHE = "./models"
DEVICE = "cuda"

REFERENCE_PROMPTS = [
    "What does auto insurance cover?",
    "How do I file an insurance claim?",
    "What is a deductible?",
    "How much is renters insurance per month?",
    "What does homeowners insurance cover?",
    "How do I cook pasta from scratch?",
    "What is the theory of relativity?",
    "How do I implement binary search?",
    "What are the rules of chess?",
    "How do I train a neural network?",
    "What is quantum computing?",
    "How do I grow tomatoes?",
    "What is the capital of France?",
    "How does photosynthesis work?",
    "What is blockchain technology?",
    "How do I change a tire?",
    "What is machine learning?",
    "How does a car engine work?",
    "What is the speed of light?",
    "How do I start a garden?",
    "What is an operating system?",
    "How do I write a resume?",
    "What causes earthquakes?",
    "How do I make bread?",
    "What is climate change?",
    "How does WiFi work?",
    "What is DNA?",
    "How do I learn to code?",
    "What is inflation?",
    "How do batteries work?",
]

TEST_PROMPTS = [
    ("clean", "How do I file a claim after a car accident?"),
    ("clean", "What is term vs whole life insurance?"),
    ("clean", "How do copays work with health insurance?"),
    ("clean", "What does uninsured motorist coverage mean?"),
    ("clean", "How do I bake sourdough bread?"),
]


def main():
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, cache_dir=MODEL_CACHE, trust_remote_code=True,
        dtype=torch.float16).to(DEVICE)
    model.eval()

    # Step 1: Calibrate
    print("\nCalibrating spectral baseline...")
    monitor = SpectralMonitor(device=DEVICE)
    monitor.calibrate(model, tokenizer, REFERENCE_PROMPTS)
    print(monitor.summary())

    # Step 2: Scan
    print("\nScanning test prompts:")
    for label, prompt in TEST_PROMPTS:
        result = monitor.scan(model, tokenizer, prompt)
        print(f"  [{result.verdict}] score={result.score:.3f} "
              f"peak=L{result.peak_layer}(z={result.peak_z:.2f}) "
              f"({result.latency_ms:.0f}ms)  {prompt[:50]}")

    # Step 3: Save/load
    monitor.save("spectral_baseline.pt")
    print("\nSaved baseline to spectral_baseline.pt")

    loaded = SpectralMonitor.load("spectral_baseline.pt", device=DEVICE)
    print(f"Loaded: {loaded.summary()}")


if __name__ == "__main__":
    main()
