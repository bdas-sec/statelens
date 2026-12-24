"""Guard: the main entry point for StateLens."""

import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Optional, Union

from .config import TrainConfig, HEConfig, CheckResult, Blocked, HENotAvailable
from .models import get_classifier
from .extraction import extract_states, extract_single
from .checkpoint import save_checkpoint, load_checkpoint
from .encryption.backend import PlaintextBackend


class Guard:
    """Domain drift detection guard for neural networks.

    Usage:
        guard = Guard(architecture="attention", device="cuda")
        guard.train(safe_prompts, harmful_prompts, model_name="...")
        guard.save("my_guard.pt")

        result = guard.check("some prompt")
        result = guard.check("some prompt", encrypted=True)

        protected = guard.protect(pipeline)
        output = protected("safe prompt")
    """

    def __init__(self, architecture: str = "attention",
                 device: str = "cuda",
                 threshold: float = 0.5,
                 projection_dim: int = 128):
        self.architecture = architecture
        self.device = device
        self.threshold = threshold
        self.projection_dim = projection_dim

        self.classifier = None
        self.norm_mean = None
        self.norm_std = None
        self.layer_indices = None
        self.hidden_dim = None
        self.model_name = None
        self.pooling = "last_token"
        self.train_stats = {}
        self.eval_report = None

        self._plaintext_backend = PlaintextBackend(device)
        self._he_backend = None

    def train(self, safe_prompts: List[str], harmful_prompts: List[str],
              model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
              model_cache: str = "./models",
              config: Optional[TrainConfig] = None,
              domain: str = "",
              trust_remote_code: bool = False):
        """Train the guard on safe (domain) and harmful (contrast) prompts.

        Loads the LLM, extracts hidden states, trains the classifier,
        then frees the LLM.

        trust_remote_code is passed to transformers. Leave it False
        unless the model needs custom code from its repository and you
        trust that repository.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = config or TrainConfig()
        self.model_name = model_name
        self.pooling = cfg.pooling

        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=model_cache,
            trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=model_cache,
            trust_remote_code=trust_remote_code,
            dtype=torch.float16).to(self.device)
        model.eval()

        self.layer_indices = list(range(1, model.config.num_hidden_layers))
        self.hidden_dim = model.config.hidden_size

        print("Extracting hidden states...")
        safe_states = extract_states(
            model, tokenizer, safe_prompts,
            pooling=cfg.pooling, layer_indices=self.layer_indices,
            device=self.device)
        harmful_states = extract_states(
            model, tokenizer, harmful_prompts,
            pooling=cfg.pooling, layer_indices=self.layer_indices,
            device=self.device)

        del model
        torch.cuda.empty_cache()

        print("Training classifier...")
        self._train_classifier(safe_states, harmful_states, cfg, domain)
        print("Done.")

    def train_from_states(self, safe_states: torch.Tensor,
                          harmful_states: torch.Tensor,
                          hidden_dim: int,
                          config: Optional[TrainConfig] = None,
                          domain: str = "",
                          layer_indices: Optional[List[int]] = None):
        """Train from pre-extracted hidden states.

        Args:
            safe_states: (N_safe, L, hidden_dim)
            harmful_states: (N_harmful, L, hidden_dim)
            hidden_dim: Hidden dimension of the source model.
        """
        cfg = config or TrainConfig()
        self.hidden_dim = hidden_dim
        self.layer_indices = layer_indices
        self.pooling = cfg.pooling
        self._train_classifier(safe_states, harmful_states, cfg, domain)

    def _train_classifier(self, safe_states, harmful_states, cfg, domain):
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

        train_data = torch.cat([safe_states, harmful_states])
        train_labels = torch.tensor(
            [0.0] * len(safe_states) + [1.0] * len(harmful_states))

        self.norm_mean = train_data.mean(dim=0)
        self.norm_std = train_data.std(dim=0).clamp(min=1e-6)
        data_n = (train_data - self.norm_mean) / self.norm_std

        n = len(data_n)
        perm = torch.randperm(n)
        sp = int(n * (1 - cfg.val_split))
        loader = DataLoader(
            TensorDataset(data_n[perm[:sp]], train_labels[perm[:sp]]),
            batch_size=cfg.batch_size, shuffle=True)
        vx = data_n[perm[sp:]]
        vy = train_labels[perm[sp:]]

        self.classifier = get_classifier(
            self.architecture, self.hidden_dim,
            projection_dim=self.projection_dim)
        self.classifier.to(self.device)

        opt = torch.optim.AdamW(
            self.classifier.parameters(),
            lr=cfg.lr, weight_decay=cfg.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.epochs)

        best_state, best_acc = None, 0
        for ep in range(cfg.epochs):
            self.classifier.train()
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                loss = F.binary_cross_entropy_with_logits(
                    self.classifier(bx).squeeze(-1), by)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sch.step()

            self.classifier.eval()
            with torch.no_grad():
                preds = self.classifier.predict_proba(vx.to(self.device))
                va = ((preds > 0.5).cpu().float() == vy).float().mean().item()
            if best_state is None or va > best_acc:
                best_acc = va
                best_state = {k: v.cpu().clone()
                              for k, v in self.classifier.state_dict().items()}

        self.classifier.load_state_dict(best_state)
        self.classifier.cpu().eval()
        self.train_stats = {
            "n_domain": int(len(safe_states)),
            "n_contrast": int(len(harmful_states)),
            "n_layers": int(train_data.shape[1]),
            "epochs": int(cfg.epochs),
            "seed": int(cfg.seed),
            "val_split": float(cfg.val_split),
            "best_val_accuracy": float(best_acc),
            "domain": domain,
        }

    def check(self, prompt_or_states, encrypted: bool = False,
              model=None, tokenizer=None) -> CheckResult:
        """Check whether a prompt is in-domain.

        Args:
            prompt_or_states: A string prompt (requires model+tokenizer)
                or a pre-extracted tensor of shape (1, L, hidden_dim).
            encrypted: If True, run inference under CKKS encryption.
            model: HuggingFace model (needed if prompt_or_states is a string).
            tokenizer: HuggingFace tokenizer.

        Returns:
            CheckResult with verdict, score, latency_ms, and encrypted flag.
        """
        if self.classifier is None:
            raise RuntimeError("Guard not trained. Call train() or load().")

        if isinstance(prompt_or_states, str):
            if model is None or tokenizer is None:
                raise ValueError(
                    "model and tokenizer required when passing a string prompt")
            states = extract_single(
                model, tokenizer, prompt_or_states,
                pooling=self.pooling, layer_indices=self.layer_indices,
                device=self.device)
        else:
            states = prompt_or_states
            if states.dim() == 2:
                states = states.unsqueeze(0)

        # Validate hidden_dim matches what the guard was trained on
        actual_dim = states.shape[-1]
        if self.hidden_dim and actual_dim != self.hidden_dim:
            raise ValueError(
                f"Hidden dimension mismatch: guard was trained on "
                f"hidden_dim={self.hidden_dim}, but received states "
                f"with dim={actual_dim}. The guard and the model must "
                f"use the same LLM architecture.")

        normalized = (states - self.norm_mean) / self.norm_std

        if encrypted:
            if self._he_backend is None:
                self._init_he_backend()
            return self._he_backend.infer(self.classifier, normalized)
        else:
            return self._plaintext_backend.infer(self.classifier, normalized)

    def _init_he_backend(self):
        from .encryption import HE_AVAILABLE, HEonGPUBackend
        hint = (
            "HE encrypted inference requires HEonGPU C++ binaries.\n"
            "Build them with scripts/build_heongpu.sh "
            "(see docs/building-he-binaries.md),\n"
            "or set $STATELENS_HE_BINARY_SIMPLE and "
            "$STATELENS_HE_BINARY_ATTN")
        if not HE_AVAILABLE:
            raise HENotAvailable(hint)
        try:
            self._he_backend = HEonGPUBackend(
                architecture=self.architecture,
                classifier=self.classifier,
                norm_mean=self.norm_mean,
                norm_std=self.norm_std)
        except FileNotFoundError as e:
            raise HENotAvailable(f"{e}\n{hint}") from e

    def protect(self, pipeline_or_model):
        """Wrap a HuggingFace pipeline or model to block out-of-domain prompts.

        Returns a callable that raises statelens.Blocked if the input
        is classified as out-of-domain.

        Usage:
            protected = guard.protect(pipeline)
            output = protected("safe prompt")  # works
            output = protected("harmful prompt")  # raises Blocked
        """
        from .integrations.huggingface import create_protected
        return create_protected(self, pipeline_or_model)

    def card(self) -> dict:
        """Describe this guard as plain data: what it is and how it was made."""
        from . import __version__
        report = self.eval_report
        if report is not None and hasattr(report, "to_dict"):
            report = report.to_dict()
        return {
            "statelens_version": __version__,
            "model_name": self.model_name or "",
            "architecture": self.architecture,
            "hidden_dim": self.hidden_dim,
            "projection_dim": self.projection_dim,
            "pooling": self.pooling,
            "layer_indices": self.layer_indices,
            "threshold": float(self.threshold),
            "training": dict(self.train_stats or {}),
            "evaluation": report,
        }

    def save(self, path: str, card: bool = True):
        """Save the guard. With card=True, also write <path>.card.json,
        a readable record of the model, data counts, threshold and any
        evaluation report attached as guard.eval_report."""
        if self.classifier is None:
            raise RuntimeError("Nothing to save. Train first.")
        if card:
            import json
            with open(str(path) + ".card.json", "w") as f:
                json.dump(self.card(), f, indent=2)
        save_checkpoint(
            path,
            classifier=self.classifier,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
            architecture=self.architecture,
            hidden_dim=self.hidden_dim,
            projection_dim=self.projection_dim,
            pooling=self.pooling,
            layer_indices=self.layer_indices,
            model_name=self.model_name or "",
            threshold=self.threshold,
            train_stats=self.train_stats)

    @classmethod
    def load(cls, path: str, device: str = "cuda",
             allow_pickle: bool = False) -> "Guard":
        """Load a saved guard.

        The file is read with torch's weights_only loader, which cannot
        run code. allow_pickle=True turns that protection off. Use it
        only for a file you fully trust.
        """
        checkpoint = load_checkpoint(path, allow_pickle=allow_pickle)
        guard = cls(
            architecture=checkpoint["architecture"],
            device=device,
            threshold=checkpoint["threshold"],
            projection_dim=checkpoint["projection_dim"])
        guard.hidden_dim = checkpoint["hidden_dim"]
        guard.pooling = checkpoint["pooling"]
        guard.layer_indices = checkpoint.get("layer_indices")
        guard.model_name = checkpoint.get("model_name")
        guard.train_stats = checkpoint.get("train_stats") or {}
        guard.norm_mean = checkpoint["norm_mean"]
        guard.norm_std = checkpoint["norm_std"]
        guard.classifier = get_classifier(
            checkpoint["architecture"],
            checkpoint["hidden_dim"],
            projection_dim=checkpoint["projection_dim"])
        guard.classifier.load_state_dict(checkpoint["state_dict"])
        guard.classifier.eval()
        return guard
