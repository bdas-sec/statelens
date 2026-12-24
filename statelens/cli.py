"""Command line interface for StateLens.

    statelens train    --domain d.txt --contrast c.txt --model NAME --out guard.pt
    statelens evaluate --guard guard.pt --model NAME --domain td.txt --contrast tc.txt
    statelens check    --guard guard.pt --model NAME "a prompt"
    statelens select   --model NAME --domain d.txt --pool pool.txt -k 50 --out picked.txt

Prompt files are plain text with one prompt per line, or JSON Lines
with a "prompt" or "text" field on each line.
"""

import argparse
import json
import sys
from typing import List, Optional


def read_prompts(path: str) -> List[str]:
    """Read prompts from a .txt (one per line) or .jsonl file."""
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if path.endswith((".jsonl", ".json")) and line.startswith("{"):
                row = json.loads(line)
                text = row.get("prompt", row.get("text"))
                if text is None:
                    raise ValueError(
                        f"{path}: each line needs a 'prompt' or 'text' field")
                prompts.append(str(text))
            else:
                prompts.append(line)
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts


def pick_device(requested: Optional[str] = None) -> str:
    import torch
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, device: str, trust_remote_code: bool = False,
               cache_dir: Optional[str] = None):
    """Load a Hugging Face causal LM and tokenizer for extraction."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        name, cache_dir=cache_dir, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, cache_dir=cache_dir, trust_remote_code=trust_remote_code,
        torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer


def _extract(model, tokenizer, prompts, device, pooling, layers, quiet):
    from .extraction import extract_states
    return extract_states(model, tokenizer, prompts, pooling=pooling,
                          layer_indices=layers, device=device,
                          show_progress=not quiet)


def cmd_train(args) -> int:
    from .config import TrainConfig
    from .evaluation import score_states, threshold_at_fpr
    from .guard import Guard

    device = pick_device(args.device)
    domain = read_prompts(args.domain)
    contrast = read_prompts(args.contrast)
    print(f"{len(domain)} domain prompts, {len(contrast)} contrast prompts, "
          f"device {device}")

    model, tokenizer = load_model(args.model, device, args.trust_remote_code,
                                  args.cache_dir)
    layers = list(range(1, model.config.num_hidden_layers))
    s = _extract(model, tokenizer, domain, device, args.pooling, layers, args.quiet)
    c = _extract(model, tokenizer, contrast, device, args.pooling, layers, args.quiet)

    guard = Guard(architecture=args.architecture, device="cpu",
                  threshold=args.threshold)
    cfg = TrainConfig(epochs=args.epochs, seed=args.seed, pooling=args.pooling)
    guard.train_from_states(s, c, hidden_dim=model.config.hidden_size,
                            config=cfg, layer_indices=layers)
    guard.model_name = args.model

    if args.dev_domain:
        dev = _extract(model, tokenizer, read_prompts(args.dev_domain), device,
                       args.pooling, layers, args.quiet)
        guard.threshold = threshold_at_fpr(score_states(guard, dev),
                                           args.target_fpr)
        print(f"threshold set to {guard.threshold:.4f} "
              f"(at most {args.target_fpr:.1%} of dev domain prompts blocked)")

    guard.save(args.out)
    print(f"saved {args.out} and {args.out}.card.json")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import evaluate, score_prompts, threshold_at_fpr
    from .guard import Guard

    device = pick_device(args.device)
    guard = Guard.load(args.guard, device="cpu")
    model, tokenizer = load_model(args.model, device, args.trust_remote_code,
                                  args.cache_dir)

    def scores(path):
        return score_prompts(guard, model, tokenizer, read_prompts(path),
                             device=device, show_progress=not args.quiet)

    threshold = guard.threshold
    if args.threshold is not None:
        threshold = args.threshold
    elif args.dev_domain:
        threshold = threshold_at_fpr(scores(args.dev_domain), args.target_fpr)

    report = evaluate(scores(args.domain), scores(args.contrast), threshold)
    print(report.summary())
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"wrote {args.out}")
    return 0


def cmd_check(args) -> int:
    from .evaluation import score_prompts
    from .guard import Guard

    prompts = list(args.prompt)
    if args.file:
        prompts += read_prompts(args.file)
    if not prompts:
        print("give a prompt or --file", file=sys.stderr)
        return 2

    device = pick_device(args.device)
    guard = Guard.load(args.guard, device="cpu")
    model, tokenizer = load_model(args.model, device, args.trust_remote_code,
                                  args.cache_dir)
    scores = score_prompts(guard, model, tokenizer, prompts, device=device)
    blocked = 0
    for prompt, score in zip(prompts, scores):
        block = score > guard.threshold
        blocked += int(block)
        if args.json:
            print(json.dumps({"prompt": prompt, "score": float(score),
                              "blocked": bool(block)}))
        else:
            print(f"{'BLOCK' if block else 'ALLOW'}  {score:.4f}  {prompt[:80]}")
    return 1 if (blocked and args.exit_code) else 0


def cmd_select(args) -> int:
    from .selection import DataSelector

    device = pick_device(args.device)
    domain = read_prompts(args.domain)
    pool = read_prompts(args.pool)
    model, tokenizer = load_model(args.model, device, args.trust_remote_code,
                                  args.cache_dir)
    d = _extract(model, tokenizer, domain, device, "mean", None, args.quiet)
    p = _extract(model, tokenizer, pool, device, "mean", None, args.quiet)
    indices, _ = DataSelector().select_contrast(
        d.mean(dim=1).numpy(), p.mean(dim=1).numpy(), k=args.k)
    with open(args.out, "w", encoding="utf-8") as f:
        for i in indices:
            f.write(json.dumps({"prompt": pool[i]}) + "\n")
    print(f"wrote {len(indices)} prompts to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    parser = argparse.ArgumentParser(
        prog="statelens",
        description="Train, evaluate and use hidden-state domain guards.")
    parser.add_argument("--version", action="version",
                        version=f"statelens-guard {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--model", required=True,
                       help="Hugging Face model name or local path")
        p.add_argument("--device", default="auto",
                       help="auto, cuda, mps or cpu (default: auto)")
        p.add_argument("--cache-dir", default=None,
                       help="Hugging Face cache directory")
        p.add_argument("--trust-remote-code", action="store_true",
                       help="allow code from the model repository to run")
        p.add_argument("--quiet", action="store_true")

    p = sub.add_parser("train", help="train a guard from two prompt files")
    common(p)
    p.add_argument("--domain", required=True, help="prompts the model should answer")
    p.add_argument("--contrast", required=True, help="prompts it should not answer")
    p.add_argument("--out", required=True, help="where to save the guard")
    p.add_argument("--architecture", choices=["simple", "attention"],
                   default="attention")
    p.add_argument("--pooling", choices=["last_token", "mean"],
                   default="last_token")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--dev-domain",
                   help="held-out domain prompts used to set the threshold")
    p.add_argument("--target-fpr", type=float, default=0.01,
                   help="share of dev domain prompts that may be blocked")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="measure a guard on held-out prompts")
    common(p)
    p.add_argument("--guard", required=True)
    p.add_argument("--domain", required=True, help="held-out domain prompts")
    p.add_argument("--contrast", required=True, help="held-out contrast prompts")
    p.add_argument("--threshold", type=float, default=None,
                   help="override the guard's saved threshold")
    p.add_argument("--dev-domain",
                   help="set the threshold from these domain prompts")
    p.add_argument("--target-fpr", type=float, default=0.01)
    p.add_argument("--out", help="write the report as JSON")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("check", help="score one or more prompts")
    common(p)
    p.add_argument("--guard", required=True)
    p.add_argument("prompt", nargs="*")
    p.add_argument("--file", help="file of prompts to score")
    p.add_argument("--json", action="store_true", help="print JSON Lines")
    p.add_argument("--exit-code", action="store_true",
                   help="exit with status 1 if any prompt is blocked")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("select", help="pick a varied contrast set from a pool")
    common(p)
    p.add_argument("--domain", required=True)
    p.add_argument("--pool", required=True, help="candidate contrast prompts")
    p.add_argument("-k", type=int, default=50, help="how many to select")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_select)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
