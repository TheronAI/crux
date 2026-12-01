import re
import sys
import json
import yaml
import torch
import argparse
import torch.nn.functional as F

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils import set_seeds
from data import get_tokenizer, create_datasets


def load_crux(checkpoint_path, config, tokenizer, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)

    keys = list(state.keys())
    if any("shared_middle." in k for k in keys):
        model_type, module_name = "Light", "model"
    else:
        indices = [
            int(m.group(1))
            for k in keys
            if (m := re.search(r"layers\.(\d+)\.", k))
        ]
        if indices and max(indices) < 5:
            model_type, module_name = "Ablation", "model_ablation"
        else:
            model_type, module_name = "Heavy", "model_heavy"

    __import__(module_name)
    model_cls = getattr(sys.modules[module_name], "Crux")
    m = config.get("model", {})
    model = model_cls(
        vocab_size=len(tokenizer),
        max_seq_len=m.get("max_seq_len", 512),
        hidden_size=m.get("hidden_size", 384),
        intermediate_size=m.get("intermediate_size", 768),
        num_layers=m.get("num_layers", 10),
        num_heads=m.get("num_heads", 8),
        dropout=0.0,
        diffusion_steps=m.get("diffusion_steps", 32),
        snr_min=m.get("snr_min", -8.0),
        snr_max=m.get("snr_max", 8.0),
        use_mask_token=m.get("use_mask_token", True),
        recursive_depth=m.get("recursive_depth", 4),
        num_middle_loops=m.get("num_middle_loops", 8),
        span_mask_prob=m.get("span_mask_prob", 0.5),
        qk_norm=m.get("qk_norm", True),
        relu_squared=m.get("relu_squared", True),
        tied_value_skip=m.get("tied_value_skip", False),
    )

    cleaned = {}
    for k, v in state.items():
        if k.startswith("_orig_mod."):
            k = k[10:]
        elif k.startswith("module."):
            k = k[7:]
        cleaned[k] = v
    model_keys = set(model.state_dict().keys())
    model.load_state_dict(
        {k: v for k, v in cleaned.items() if k in model_keys}, strict=False
    )
    model = model.to(device)
    model.eval()
    return model, model_type, checkpoint


def _run_stack(model, x, context, t_emb, input_ids=None):
    if hasattr(model, "entry_layer"):  # Light: entry -> looped middle -> exit
        x, context = model.entry_layer(x, context)
        value_skip = None
        if getattr(model, "tied_value_skip", False) and input_ids is not None:
            tok = model.token_embedding(input_ids[-1:]).unsqueeze(0)
            value_skip = torch.cat(
                [tok.new_zeros(1, 4, tok.shape[-1]), tok], dim=1
            )
        loop_embedding = getattr(model, "loop_embedding", None)
        for i in range(model.num_middle_loops):
            loop_emb = None
            if loop_embedding is not None:
                loop_emb = loop_embedding.weight[i].to(x.dtype).unsqueeze(0)
                context_step = context + loop_emb
            else:
                context_step = context
            x, context = model.shared_middle(x, context_step)
            if loop_emb is not None:
                context = context - loop_emb
            processed = model.recursive(
                x[:, 4:], context[:, 4:][:, -1:], t_emb=t_emb
            )
            x = torch.cat([x[:, :4], processed], dim=1)
            if value_skip is not None:
                x = x + model.value_skip_gate.to(x.dtype) * value_skip
        x, context = model.exit_layer(x, context)
    elif hasattr(model, "recursive_norm"):  # Heavy: recursion at midpoint
        for i, layer in enumerate(model.layers):
            x, context = layer(x, context)
            if i == len(model.layers) // 2:
                processed = model.recursive(
                    x[:, 4:], context[:, 4:][:, -1:], t_emb=t_emb
                )
                x = torch.cat([x[:, :4], model.recursive_norm(processed)], dim=1)
    else:
        for layer in model.layers:
            x, context = layer(x, context)
    return x


def ar_next_logits(model, prefix_ids):
    device = prefix_ids.device
    B, L = 1, prefix_ids.shape[0]
    token_emb = model.token_embedding(prefix_ids.unsqueeze(0))
    pos_emb = model.positional_embedding(torch.arange(L, device=device).unsqueeze(0))
    t_emb = model.get_timestep_embedding(
        torch.zeros((1,), device=device, dtype=torch.long)
    ).to(token_emb.dtype)
    t_emb = model.time_embed(t_emb)
    hidden = token_emb + pos_emb + t_emb.unsqueeze(1)

    sinks = model.attention_sinks.unsqueeze(0).expand(B, -1, -1)
    x = torch.cat([sinks, hidden[:, -1:]], dim=1)
    context = torch.cat([sinks, hidden], dim=1)

    x = _run_stack(model, x, context, t_emb, prefix_ids)
    x = model.output_norm(x[:, 4:])
    x = model.diffusion_head(x)
    x = x + 0.1 * model.adapter(x)
    return F.linear(x, model.token_embedding.weight[: model.vocab_size])[0, 0]


def ar_loglikelihood(model, ctx_ids, cont_ids, bos_token_id=0):
    device = next(model.parameters()).device
    ctx = torch.as_tensor(ctx_ids, dtype=torch.long, device=device)
    cont = torch.as_tensor(cont_ids, dtype=torch.long, device=device)
    if len(ctx) == 0:  # stand-in for BOS so the query stream has a token
        ctx = torch.tensor([bos_token_id], dtype=torch.long, device=device)
    ids = torch.cat([ctx, cont])
    total, greedy = 0.0, len(cont) > 0
    with torch.no_grad():
        for i in range(len(ctx), len(ids)):
            logits = ar_next_logits(model, ids[:i])
            log_probs = F.log_softmax(logits, dim=-1)
            total += log_probs[ids[i]].item()
            if logits.argmax().item() != ids[i].item():
                greedy = False
    return total, greedy


def causal_aux_loss(model, input_ids, prefix_len=64):
    device = input_ids.device
    B, L = input_ids.shape
    if L < 2:
        return None
    losses = []
    for b in range(B):
        j = int(torch.randint(1, L, (1,), device=device).item())
        prefix = input_ids[b, max(0, j - prefix_len) : j]
        logits = ar_next_logits(model, prefix)
        losses.append(
            F.cross_entropy(logits.unsqueeze(0), input_ids[b, j : j + 1])
        )
    return torch.stack(losses).mean()


def diffusion_metrics(model, dataset, max_blocks=100, batch_size=8, fractions=(0.25, 0.5, 0.75, 1.0)):
    device = next(model.parameters()).device
    model.eval()
    T = model.diffusion_steps
    blocks = []
    for example in dataset:
        blocks.append(
            torch.as_tensor(example["input_ids"], dtype=torch.long, device=device)
        )
        if len(blocks) >= max_blocks:
            break
    if not blocks:
        return {}
    n = len(blocks)
    mask_token = (
        torch.tensor(model.mask_token_id, device=device)
        if model.use_mask_token
        else None
    )
    out = {}
    for frac in fractions:
        t = min(T - 1, max(0, int(frac * (T - 1))))
        correct = masked_count = masked_n = 0
        masked_loss_sum = all_loss_sum = 0.0
        for start in range(0, n, batch_size):
            batch = torch.stack(blocks[start : start + batch_size])
            timesteps = torch.full((batch.shape[0],), t, device=device, dtype=torch.long)
            mask_prob = 1.0 - model.alphas_cumprod[timesteps].view(-1, 1)
            mask = torch.bernoulli(mask_prob.expand_as(batch)).bool()
            if model.use_mask_token:
                noisy = torch.where(mask, mask_token, batch)
            else:
                random = torch.randint(0, model.vocab_size, batch.shape, device=device)
                noisy = torch.where(mask, random, batch)
            with torch.no_grad():
                hidden = model.backbone(noisy, timesteps)
                logits = F.linear(hidden, model.token_embedding.weight[: model.vocab_size])
            losses = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                batch.reshape(-1),
                reduction="none",
            ).view_as(batch)
            all_loss_sum += losses.sum().item()
            masked_n += batch.numel()
            if mask.any():
                pred = logits.argmax(-1)
                correct += int((pred[mask] == batch[mask]).sum())
                masked_loss_sum += losses[mask].sum().item()
                masked_count += int(mask.sum())
        out[f"t{t:02d}"] = {
            "mask_fraction": round(masked_count / masked_n, 4),
            "masked_top1_acc": round(correct / max(masked_count, 1), 4),
            "masked_loss": round(masked_loss_sum / max(masked_count, 1), 4),
            "all_token_loss": round(all_loss_sum / masked_n, 4),
        }
    return out


def cloze_probe(model, dataset, max_blocks=100, batch_size=8, span_lengths=(4, 8, 16)):
    device = next(model.parameters()).device
    model.eval()
    blocks = []
    for example in dataset:
        blocks.append(
            torch.as_tensor(example["input_ids"], dtype=torch.long, device=device)
        )
        if len(blocks) >= max_blocks:
            break
    if not blocks:
        return {}
    n = len(blocks)
    mask_probs = 1.0 - model.alphas_cumprod.float()
    out = {}
    for span_len in span_lengths:
        correct = total = 0
        ce_sum = 0.0
        timesteps_used = []
        for start in range(0, n, batch_size):
            chunk = torch.stack(blocks[start : start + batch_size])
            B, L = chunk.shape
            cur_span = min(span_len, L - 1)
            t = int(torch.argmin((mask_probs - cur_span / L).abs()).item())
            timesteps = torch.full((B,), t, device=device, dtype=torch.long)
            starts = torch.randint(0, L - cur_span + 1, (B,), device=device)
            positions = starts[:, None] + torch.arange(cur_span, device=device)[None, :]
            noisy = chunk.clone()
            if model.use_mask_token:
                noisy.scatter_(1, positions, torch.full_like(positions, model.mask_token_id))
            else:
                random_tokens = torch.randint(
                    0, model.vocab_size, (B, cur_span), device=device
                )
                noisy.scatter_(1, positions, random_tokens)
            with torch.no_grad():
                hidden = model.backbone(noisy, timesteps)
                logits = F.linear(hidden, model.token_embedding.weight[: model.vocab_size])
            index = positions.unsqueeze(-1).expand(-1, -1, logits.size(-1))
            span_logits = torch.gather(logits, 1, index)
            targets = torch.gather(chunk, 1, positions)
            ce_sum += F.cross_entropy(
                span_logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            ).item()
            correct += int((span_logits.argmax(-1) == targets).sum())
            total += B * cur_span
            timesteps_used.append(t)
        out[f"span{span_len:02d}"] = {
            "timestep": round(sum(timesteps_used) / len(timesteps_used), 1),
            "target_mask_fraction": round(
                min(span_len, blocks[0].shape[0] - 1) / blocks[0].shape[0], 4
            ),
            "top1_acc": round(correct / max(total, 1), 4),
            "cross_entropy": round(ce_sum / max(total, 1), 4),
        }
    return out


def make_cloze_table(metrics):
    lines = [
        "| Span | Timestep | Target mask | Top-1 acc | CE |",
        "|-----:|---------:|------------:|----------:|---:|",
    ]
    for name, v in metrics.items():
        lines.append(
            f"| {name} | {v['timestep']:.1f} | {v['target_mask_fraction']:.3f} "
            f"| {v['top1_acc']:.4f} | {v['cross_entropy']:.4f} |"
        )
    return "\n".join(lines)


def make_diffusion_table(metrics):
    lines = [
        "| Timestep | Mask frac | Masked top-1 | Masked loss | All-token loss |",
        "|---------:|----------:|-------------:|------------:|---------------:|",
    ]
    for t, v in metrics.items():
        lines.append(
            f"| {t} | {v['mask_fraction']:.3f} | {v['masked_top1_acc']:.4f} "
            f"| {v['masked_loss']:.4f} | {v['all_token_loss']:.4f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Diffusion-native CRUX evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-blocks", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    config = yaml.safe_load(Path(args.config).read_text())
    tokenizer = get_tokenizer()
    model, model_type, _ = load_crux(args.checkpoint, config, tokenizer, args.device)
    print(f"Loaded {model_type} checkpoint from {args.checkpoint}")

    _, d = config.get("model", {}), config.get("data", {})
    _, val_dataset = create_datasets(
        tokenizer=tokenizer,
        data_path=d.get("path", "data/MiniPile_DensityTiny"),
        seq_len=d.get("seq_len", 512),
        hf_dataset_name=d.get("dataset", "Marcus2112/minipile_density-proportioned_tiny"),
        streaming=d.get("streaming", False),
        val_docs=d.get("val_docs", 500),
    )
    metrics = diffusion_metrics(
        model, val_dataset, max_blocks=args.max_blocks, batch_size=args.batch_size
    )
    table = make_diffusion_table(metrics)
    print("\n" + table)

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "diffusion_results.json").write_text(json.dumps(metrics, indent=2))
        (out / "diffusion_results_table.txt").write_text(table + "\n")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
