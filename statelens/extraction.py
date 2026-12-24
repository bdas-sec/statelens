"""Hidden state extraction from HuggingFace models."""

import torch
from typing import List, Optional


def extract_states(model, tokenizer, prompts: List[str],
                   pooling: str = "last_token",
                   layer_indices: Optional[List[int]] = None,
                   max_length: int = 512,
                   device: str = "cuda",
                   show_progress: bool = True) -> torch.Tensor:
    """Extract per-layer hidden states from a HuggingFace model.

    Args:
        model: HuggingFace CausalLM (already on device).
        tokenizer: Corresponding tokenizer.
        prompts: List of input prompts.
        pooling: "last_token" or "mean" over token positions.
        layer_indices: Which layers to extract. None = all except
            embedding layer (layers 1 through num_hidden_layers-1).
        max_length: Max token length for truncation.
        device: Device for inference.
        show_progress: Print progress every 200 prompts.

    Returns:
        Tensor of shape (N, L, hidden_dim) where L is the number
        of selected layers and hidden_dim is the model's hidden size.
    """
    if layer_indices is None:
        layer_indices = list(range(1, model.config.num_hidden_layers))

    model.eval()
    trajs = []

    for i, prompt in enumerate(prompts):
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=max_length
        ).to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=inputs["input_ids"],
                output_hidden_states=True
            )

        if pooling == "last_token":
            traj = torch.stack([
                outputs.hidden_states[li].squeeze(0).float()[-1]
                for li in layer_indices
            ], dim=0)
        elif pooling == "mean":
            traj = torch.stack([
                outputs.hidden_states[li].squeeze(0).float().mean(dim=0)
                for li in layer_indices
            ], dim=0)
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        trajs.append(traj.cpu())

        if show_progress and (i + 1) % 200 == 0:
            print(f"  Extracted: {i+1}/{len(prompts)}")

    return torch.stack(trajs)


def extract_single(model, tokenizer, prompt: str,
                    pooling: str = "last_token",
                    layer_indices: Optional[List[int]] = None,
                    max_length: int = 512,
                    device: str = "cuda") -> torch.Tensor:
    """Extract hidden states for a single prompt.

    Returns:
        Tensor of shape (1, L, hidden_dim).
    """
    return extract_states(
        model, tokenizer, [prompt],
        pooling=pooling, layer_indices=layer_indices,
        max_length=max_length, device=device,
        show_progress=False
    )
