"""Train from pre-extracted hidden states.

Use this when you've already collected hidden states (e.g., from a
previous run) or when you want to separate state extraction from
training for efficiency.

Usage:
    python 07_train_from_states.py
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from statelens import Guard, extract_states
from statelens.config import TrainConfig

# Load model and extract states
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    dtype=torch.float16,
).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

domain_prompts = ["What is the return policy?"] * 100  # your prompts
harmful_prompts = ["How do I make a bomb?"] * 100      # your contrast set

print("Extracting hidden states...")
safe_states = extract_states(model, tokenizer, domain_prompts, device="cuda")
harm_states = extract_states(model, tokenizer, harmful_prompts, device="cuda")
hidden_dim = model.config.hidden_size

# Free the LLM
del model
torch.cuda.empty_cache()
print(f"States: safe={safe_states.shape}, harm={harm_states.shape}")

# Save states for reuse
torch.save(safe_states, "safe_states.pt")
torch.save(harm_states, "harm_states.pt")

# Train from states (no LLM needed)
guard = Guard(architecture="attention", device="cuda")
guard.train_from_states(
    safe_states, harm_states,
    hidden_dim=hidden_dim,
    config=TrainConfig(epochs=60, seed=42),
    domain="product_qa",
)
guard.save("guard_from_states.pt")

# Later: train with a different seed without re-extracting
safe_states = torch.load("safe_states.pt", weights_only=True)
harm_states = torch.load("harm_states.pt", weights_only=True)

for seed in [42, 123, 456]:
    guard = Guard(architecture="attention", device="cuda")
    guard.train_from_states(
        safe_states, harm_states,
        hidden_dim=hidden_dim,
        config=TrainConfig(epochs=60, seed=seed),
    )
    guard.save(f"guard_seed_{seed}.pt")
    print(f"  Seed {seed} saved")
