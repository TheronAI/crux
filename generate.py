import sys
import torch
import argparse

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model import Crux
from data import get_tokenizer
from utils import set_seeds

device = "cuda" if torch.cuda.is_available() else "cpu"


def move_cursor(n):
    sys.stdout.write(f"\033[{n}A")


def generate(model, tokenizer, prompt, num_tokens=50, seed=42):
    set_seeds(seed)

    prompt_tokens = tokenizer.encode(
        prompt, return_tensors="pt", max_length=512, truncation=True
    )
    seq_len = prompt_tokens.shape[1]
    target_len = seq_len + num_tokens

    input_device = next(model.parameters()).device
    target_len = min(target_len, model.positional_embedding.num_embeddings)

    print("\n#" * 70)
    print(f'\nPrompt: "{prompt}"')
    print(f"Device: {input_device}")
    print(f"Generating: {target_len - seq_len} tokens")
    print(f"Target length: {target_len} tokens")

    if model.mask_token_id is not None:
        current_ids = torch.full(
            (1, target_len), model.mask_token_id, device=input_device, dtype=torch.long
        )
    else:
        current_ids = torch.randint(
            0, model.vocab_size, (1, target_len), device=input_device
        )
    
    current_ids[:, :seq_len] = prompt_tokens[0][:seq_len].to(input_device)
    T = model.diffusion_steps

    print("\n=" * 70)
    print("\n[DIFFUSION DENOISING]")
    print(f"Steps: {T}")

    first_block = True
    for t in reversed(range(T)):
        noise_level = 1 - model.alphas_cumprod[t].item()

        with torch.no_grad():
            timesteps = torch.full((1,), t, device=input_device, dtype=torch.long)
            logits = model(current_ids, timesteps)
            probs = torch.softmax(logits[:, seq_len:], dim=-1)
            if t == 0:
                next_tokens = torch.argmax(probs, dim=-1)
            else:
                next_tokens = torch.multinomial(
                    probs.reshape(-1, model.vocab_size), 1
                ).reshape(1, -1)
            current_ids = torch.cat([current_ids[:, :seq_len], next_tokens], dim=1)
            next_token = next_tokens[0, 0]

        if t % 4 == 0 or t == 0:
            progress = ((T - 1 - t) / (T - 1)) * 100
            bar_len = 30
            filled = int(bar_len * progress / 100)
            bar = "█" * filled + "░" * (bar_len - filled)

            partial_output = tokenizer.decode(
                current_ids[0, : seq_len + 1], skip_special_tokens=True
            )

            if not first_block:
                move_cursor(5)
            first_block = False

            sys.stdout.write(
                "\r\033[K"
                + f"┌─ Step {t:2d}/{T - 1} ─┐ Noise: {noise_level:.3f} │ {bar} {progress:5.1f}%\n"
            )
            sys.stdout.write(
                "\r\033[K"
                + "├──────────────────────────────────────────────────────────────┤\n"
            )
            sys.stdout.write(
                "\r\033[K" + f'│ Output: "{partial_output[:50]:<50} │\n'
            )
            sys.stdout.write(
                "\r\033[K"
                + f"│ Token {seq_len}: {next_token.item():5d} → {tokenizer.decode([next_token.item()]):<10}\n"
            )
            sys.stdout.write(
                "\r\033[K"
                + "└──────────────────────────────────────────────────────────────┘\n"
            )
            sys.stdout.flush()

    print("=" * 70)

    final_text = tokenizer.decode(current_ids[0], skip_special_tokens=True)

    print(f'\nPrompt: "{prompt}"')
    print(f'Generated: "{final_text[len(prompt):]}"')
    print(f"Total tokens: {len(current_ids[0])}")

    return final_text


def main():
    parser = argparse.ArgumentParser(description="Generate text with CRUX model")
    parser.add_argument("prompt", type=str, nargs="+", help="Prompt text")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--num-tokens", type=int, default=50,
                        help="Number of tokens to generate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    prompt = " ".join(args.prompt)
    print("Loading tokenizer...")
    tokenizer = get_tokenizer()
    print("\nLoading CRUX model...")
    model = None

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            cleaned_state_dict = {}
            state_dict = checkpoint["model_state_dict"]
            
            for k, v in state_dict.items():
                if k.startswith("_orig_mod."):
                    k = k[10:]
                elif k.startswith("module."):
                    k = k[7:]
                cleaned_state_dict[k] = v

            vocab_size = len(tokenizer)
            vocab_rows = cleaned_state_dict["token_embedding.weight"].shape[0]
            if vocab_rows < vocab_size:
                raise SystemExit(
                    "Checkpoint embedding "
                    f"({vocab_rows} rows) is smaller than the Qwen3 vocabulary "
                    f"({vocab_size} tokens): it was trained with a different "
                    "tokenizer. Retrain with the current tokenizer."
                )
            use_mask_token = vocab_rows > vocab_size
            
            diffusion_steps = cleaned_state_dict["alphas_cumprod"].shape[0]
            model = Crux(
                vocab_size=vocab_size,
                max_seq_len=512,
                diffusion_steps=diffusion_steps,
                use_mask_token=use_mask_token,
            )

            model_keys = set(model.state_dict().keys())
            cleaned_state_dict = {
                k: v for k, v in cleaned_state_dict.items() if k in model_keys
            }
            
            result = model.load_state_dict(cleaned_state_dict, strict=False)
            if result.missing_keys or result.unexpected_keys:
                print(
                    f"  (key mismatches: missing={result.missing_keys[:5]}, "
                    f"unexpected={result.unexpected_keys[:5]})"
                )
            print(f"Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"Warning: Checkpoint not found at {checkpoint_path}")

    if model is None:
        print("Using untrained model")
        model = Crux(
            vocab_size=len(tokenizer), max_seq_len=512,
            diffusion_steps=32, use_mask_token=True,
        )

    model = model.to(device)
    model.eval()

    print("\nModel:")
    print(f"\tVocab: {model.vocab_size}, Steps: {model.diffusion_steps}")
    print(f"\tLayers: {model.num_layers}, Hidden: {model.hidden_size}")

    _ = generate(
        model, tokenizer, prompt,
        num_tokens=args.num_tokens,
        seed=args.seed
    )

    print("\n#" * 70)


if __name__ == "__main__":
    main()
