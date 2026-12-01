import re
import sys
import json
import yaml
import torch
import argparse

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data import get_tokenizer
from huggingface_hub import HfApi


def detect_architecture(state):
    if any("shared_middle." in k for k in state):
        return "light"
    layer_indices = [
        int(match.group(1))
        for k in state
        if (match := re.search(r"layers\.(\d+)\.", k))
    ]
    return "ablation" if layer_indices and max(layer_indices) < 5 else "heavy"


def infer_config(state, arch, tokenizer, config):
    model_cfg = config.get("model", {})
    emb = state["token_embedding.weight"]
    vocab_size = len(tokenizer)
    if emb.shape[0] < vocab_size:
        raise SystemExit(
            f"Checkpoint embedding ({emb.shape[0]} rows) is smaller than the "
            f"Qwen3 vocabulary ({vocab_size} tokens): it was trained with a "
            "different tokenizer."
        )
    use_mask_token = emb.shape[0] > vocab_size

    layer_indices = [
        int(match.group(1))
        for k in state
        if (match := re.search(r"layers\.(\d+)\.", k))
    ]

    ffn_key = "entry_layer.ffn.0.weight" if arch == "light" else "layers.0.ffn.0.weight"

    return {
        "architecture": arch,
        "vocab_size": vocab_size,
        "max_seq_len": state["positional_embedding.weight"].shape[0],
        "hidden_size": emb.shape[1],
        "intermediate_size": state[ffn_key].shape[0]
        if ffn_key in state
        else model_cfg.get("intermediate_size", 768),
        "num_layers": model_cfg.get("num_layers", 10)
        if arch == "light"
        else max(layer_indices) + 1,
        "num_heads": model_cfg.get("num_heads", 8),
        "dropout": model_cfg.get("dropout", 0.1),
        "diffusion_steps": state["alphas_cumprod"].shape[0],
        "snr_min": model_cfg.get("snr_min", -8.0),
        "snr_max": model_cfg.get("snr_max", 8.0),
        "use_mask_token": use_mask_token,
        "recursive_depth": 0
        if arch == "ablation"
        else model_cfg.get("recursive_depth", 4),
        "num_middle_loops": state["loop_embedding.weight"].shape[0]
        if "loop_embedding.weight" in state
        else model_cfg.get("num_middle_loops", 8),
        "qk_norm": model_cfg.get("qk_norm", True),
        "relu_squared": model_cfg.get("relu_squared", True),
        "tied_value_skip": model_cfg.get("tied_value_skip", False),
        "_note": "Values absent from the checkpoint are read from config.yaml.",
    }


def make_model_card(repo_id, filename, cfg, step, num_params):
    return f"""---
library_name: pytorch
tags:
- text-generation
- diffusion
---

# CRUX ({cfg["architecture"]})

Nested recursive discrete-diffusion language model, trained with the Qwen3-8B tokenizer.

| Setting | Value |
| --- | --- |
| Architecture | `{cfg["architecture"]}` |
| Parameters | {num_params / 1e6:.1f}M |
| Context length | {cfg["max_seq_len"]} |
| Diffusion steps | {cfg["diffusion_steps"]} |
| Mask token | {cfg["use_mask_token"]} |
| Train step | {step} |

## Load

```bash
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "{filename}")
```

Then generate with the CRUX repo's script:

```bash
python generate.py "My name is" --checkpoint "$path" --num-tokens 5
```
"""


def main():
    parser = argparse.ArgumentParser(
        description="Upload a CRUX checkpoint to the HF Hub"
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint")
    parser.add_argument(
        "--repo-id", required=True, help="Target repo, e.g. <user>/crux-light"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Config for values not stored in the checkpoint",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Filename for the checkpoint in the repo (default: original name)",
    )
    parser.add_argument(
        "--private", action="store_true", help="Create the repo as private"
    )
    parser.add_argument(
        "--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect the inferred config without uploading",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}

    print("Loading tokenizer and checkpoint...")
    tokenizer = get_tokenizer()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)

    arch = detect_architecture(state)
    cfg = infer_config(state, arch, tokenizer, config)
    step = checkpoint.get("step", "unknown")
    num_params = sum(v.numel() for k, v in state.items() if k != "alphas_cumprod")

    filename = args.filename or ckpt_path.name
    config_json = json.dumps(cfg, indent=2) + "\n"
    card = make_model_card(args.repo_id, filename, cfg, step, num_params)

    print(f"Architecture: {arch} ({num_params / 1e6:.1f}M params, step {step})")
    print(config_json)
    print(f"Files: {filename}, config.json, README.md -> {args.repo_id}")

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    api = HfApi(token=args.token)
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)

    for content, name in [
        (str(ckpt_path), filename),
        (config_json.encode("utf-8"), "config.json"),
        (card.encode("utf-8"), "README.md"),
    ]:
        api.upload_file(
            path_or_fileobj=content,
            path_in_repo=name,
            repo_id=args.repo_id,
            commit_message=f"Upload CRUX {arch} checkpoint",
        )
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
