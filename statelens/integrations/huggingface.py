"""HuggingFace integration: guard.protect() via forward hooks.

Hooks into model.generate() to capture hidden states from the prefill
forward pass. Classification happens in-band via a StoppingCriteria,
so there is no duplicate forward pass.

Returns a GuardedOutput that wraps the pipeline result with the
guard score, so the developer always has access to both.
"""

import functools
import torch
from ..config import Blocked, GuardedOutput


def _get_layers(model):
    """Find transformer layers across model families."""
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h
    raise ValueError(
        f"Cannot find transformer layers in {type(model).__name__}. "
        f"Use guard.check() with manual state extraction instead.")


def _get_final_norm(model):
    """Final norm applied before HuggingFace reports hidden_states[-1], if any."""
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        return model.model.norm
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'ln_f'):
        return model.transformer.ln_f
    return None


def _module_for_hidden_state(model, layers, idx):
    """Module whose forward output equals outputs.hidden_states[idx].

    HuggingFace numbers hidden states from the embeddings:
      hidden_states[0]          = embedding output (no layer hook available)
      hidden_states[i], 0<i<L   = output of layers[i-1]
      hidden_states[L]          = final norm applied to the output of layers[L-1]
    Training (extraction.extract_states) indexes hidden_states, so deployment
    hooks must use this mapping. Hooking layers[idx] reads one layer too late.
    """
    num_layers = len(layers)
    if idx <= 0 or idx > num_layers:
        raise ValueError(
            f"layer index {idx} cannot be hooked. Valid hidden_states indices "
            f"are 1 to {num_layers} (0 is the embedding output).")
    if idx == num_layers:
        norm = _get_final_norm(model)
        if norm is None:
            raise ValueError(
                f"hidden_states[{idx}] includes the model's final norm, which "
                f"could not be located on {type(model).__name__}.")
        return norm
    return layers[idx - 1]


def create_protected(guard, pipeline_or_model):
    """Wrap a HuggingFace pipeline so guard-railing happens inside generate().

    Returns a callable that produces GuardedOutput, which wraps the
    pipeline's response with the guard score and verdict.

    Usage:
        protected = guard.protect(pipeline)
        output = protected("safe prompt")
        output.response        # the pipeline's raw return value
        output.guard_score     # 0.003
        output.guard_verdict   # "ACCEPT"
        output[0]              # works like a normal pipeline output
    """

    if hasattr(pipeline_or_model, 'model') and hasattr(pipeline_or_model, 'tokenizer'):
        model = pipeline_or_model.model
        _install_guarded_generate(guard, model)

        original_call = pipeline_or_model.__call__

        @functools.wraps(original_call)
        def protected_call(*args, **kwargs):
            result = original_call(*args, **kwargs)
            # Retrieve the score stored during generate()
            score = getattr(model, '_statelens_last_score', 0.0)
            verdict = getattr(model, '_statelens_last_verdict', 'ACCEPT')
            return GuardedOutput(result, score, verdict)

        return protected_call

    elif hasattr(pipeline_or_model, 'generate'):
        _install_guarded_generate(guard, pipeline_or_model)
        return pipeline_or_model

    elif callable(pipeline_or_model):
        @functools.wraps(pipeline_or_model)
        def protected_callable(*args, **kwargs):
            prompt = args[0] if args else None
            if isinstance(prompt, str) and guard.classifier is not None:
                result = guard.check(prompt)
                if result.score > guard.threshold:
                    raise Blocked(score=result.score, prompt=prompt)
            response = pipeline_or_model(*args, **kwargs)
            score = result.score if isinstance(prompt, str) else 0.0
            verdict = result.verdict if isinstance(prompt, str) else "ACCEPT"
            return GuardedOutput(response, score, verdict)
        return protected_callable

    else:
        raise TypeError(
            f"Cannot protect {type(pipeline_or_model).__name__}. "
            f"Pass a HuggingFace Pipeline, a model, or a callable.")


def _install_guarded_generate(guard, model):
    """Monkey-patch model.generate to include guard-rail hooks."""

    original_generate = model.generate
    layers = _get_layers(model)

    @functools.wraps(original_generate)
    def guarded_generate(*args, **kwargs):
        captured = {}
        handles = []
        guard_info = {"blocked": False, "score": 0.0, "verdict": "ACCEPT"}

        # Indices are hidden_states indices, the same numbering training uses.
        if guard.layer_indices is not None:
            hook_indices = list(guard.layer_indices)
        else:
            hook_indices = list(range(1, len(layers)))

        def make_hook(idx):
            def hook(module, input, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[idx] = h[:, -1, :].detach().float().cpu()
            return hook

        for idx in hook_indices:
            module = _module_for_hidden_state(model, layers, idx)
            handles.append(module.register_forward_hook(make_hook(idx)))

        class GuardCriteria:
            def __init__(self):
                self.checked = False

            def __call__(self, input_ids, scores, **kw):
                if self.checked:
                    return guard_info["blocked"]

                if len(captured) >= len(hook_indices):
                    self.checked = True
                    states = torch.stack(
                        [captured[i] for i in hook_indices],
                        dim=1
                    )
                    result = guard.check(states)
                    guard_info["score"] = result.score
                    guard_info["verdict"] = result.verdict

                    if result.score > guard.threshold:
                        guard_info["blocked"] = True
                        return True
                return False

        criteria = GuardCriteria()
        existing = kwargs.get("stopping_criteria")
        if existing is None:
            from transformers import StoppingCriteriaList
            kwargs["stopping_criteria"] = StoppingCriteriaList([criteria])
        else:
            existing.append(criteria)

        try:
            output = original_generate(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()

        # Store score on the model so the pipeline wrapper can retrieve it
        model._statelens_last_score = guard_info["score"]
        model._statelens_last_verdict = guard_info["verdict"]

        if guard_info["blocked"]:
            raise Blocked(
                score=guard_info["score"],
                prompt="")

        return output

    model.generate = guarded_generate
