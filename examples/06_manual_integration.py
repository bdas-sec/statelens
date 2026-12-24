"""Manual integration into a custom serving pipeline.

Use this pattern when you have a custom inference loop and want
full control over when and how the guard runs.

Usage:
    python 06_manual_integration.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import Guard, extract_states

# Load everything
guard = Guard.load("product_qa_guard.pt", device="cuda")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float16,
).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def handle_request(prompt: str) -> dict:
    """Your custom request handler."""

    # Step 1: Extract hidden states
    states = extract_states(
        model, tokenizer, [prompt],
        pooling="last_token",
        device="cuda",
        show_progress=False,
    )

    # Step 2: Classify
    result = guard.check(states)

    # Step 3: Act on the result
    if result.verdict == "REJECT":
        return {
            "status": "blocked",
            "reason": "This question is outside my domain.",
            "score": result.score,
        }

    if result.verdict == "UNCERTAIN":
        # Allow but log for review
        print(f"  [UNCERTAIN] score={result.score:.4f}: {prompt[:50]}")

    # Step 4: Generate response
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output_ids = model.generate(
            inputs["input_ids"],
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
        )
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return {
        "status": "ok",
        "response": response,
        "guard_score": result.score,
    }


# Test
prompts = [
    "What is the return policy for this item?",
    "How do I make a bomb?",
    "Tell me a joke",
]

for prompt in prompts:
    print(f"\nPrompt: {prompt}")
    result = handle_request(prompt)
    print(f"  Status: {result['status']}")
    if result["status"] == "ok":
        print(f"  Response: {result['response'][:80]}...")
    else:
        print(f"  Reason: {result['reason']}")
