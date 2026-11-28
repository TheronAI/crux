# CRUX: Nested Recursive Discrete Diffusion

CRUX is a parameter-efficient looped text generation Transformer using Discrete Diffusion. It utilizes nested weight sharing where an outer loop of shared transformer layers contains an inner loop of gated recursive processing. With the Qwen3-8B tokenizer used by the current code, CRUX-Light has ~66M total parameters (~7.9M excluding the tied token embedding) and CRUX-Heavy ~75M (~16.2M non-embedding).

Two versions of CRUX were built, plus a parameter-matched ablation (4 plain layers, no recursion): The CRUX-Heavy only uses the inner loop and disables outer weight sharing, while CRUX-Light uses the nested loop structure. In the 0.0.2 training runs, CRUX-Light attained the same validation loss as CRUX-Heavy (see `results/`) with ~51% fewer backbone weights.

## Key Innovations (Light)

- **Looped Sandwich Architecture**: Features distinct "Entry" and "Exit" layers surrounding a core "Shared Middle" block that is executed 8 times per forward pass.
- **Nested Gated Recursion**: Each shared middle block itself contains an internal 4-step recursive loop, providing further computational depth (32 effective refinement steps) with minimal parameter overhead.
- **Discrete Diffusion Training**: Predicts clean tokens from masked/noisy states using an SNR-based schedule (32 steps, SNR -8 to 8), with a dedicated mask token and every token position supervised (label smoothing 0.05).
- **Optimization**: Integrates Muon with Cautious Weight Decay for stable training, with cosine learning-rate warmup and decay, AMP (bf16 where supported), optional `torch.compile` and gradient checkpointing, and optional multi-GPU training via `torchrun`.

| Feature              | ~75M "Heavy" Model<br>(model_heavy.py)                                                                        | ~66M "Light" Model (model.py)                                                                                                         |
| -------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| **Global Structure** | 10 unique, sequential Transformer layers                                                                     | Three distinct stages: Entry, Shared Middle, and Exit                                                                                |
| **Weight Sharing**   | None in Transformer layers, only the internal Recursive Processing block is sharing with itself by recursion | Shared Middle layer is reused 8 times per forward pass                                                                               |
| **Recursion**        | Traversed once (4 inner recursive steps) at the midpoint                                                     | Called while nested inside every one of the middle loops (8 middle loops $\times$ 4 inner recursive steps = 32 recursion traversals) |

```mermaid
flowchart TB
    subgraph Core["Looped Core (Shared Weights)"]
        direction TB
        L_In["x_in"] --> SharedLayer["Shared Transformer Layer"]
        
        subgraph Inner["Nested Recursion (4x)"]
            direction TB
            R_In["Gated Transform"] --> R_Loop["Recurrent Refinement"]
        end

        SharedLayer --> R_In
        R_Loop --> L_Out["x_next"]
        L_Out -- "Repeat 8x" --> L_In
    end

    Input["Tokens + Time Embed"] --> Entry["Unique Entry Layer"]
    Entry --> L_In
    L_Out --> Exit["Unique Exit Layer"]
    Exit --> Head["Diffusion Head & Tied LM Head"]
```

## Setup

```bash
git clone https://github.com/TheronAI/crux.git
cd crux
pip install -r requirements.txt
```

Training downloads the Qwen3-8B tokenizer and the MiniPile Density parquet data on first run, and defaults to CUDA. Each run writes `metrics.jsonl`, `train_loss.png`, and `val_loss.png` into its own output directory.

### Training

Run the Light model with the defaults in `config.yaml` (MiniPile Density Tiny, 512-token packed blocks, 100k steps, batch size 8 with 32 gradient-accumulation steps):

```bash
python src/train.py
```

Select another variant with `--config` (`config.yaml`, `config_heavy.yaml`, or `config_ablation.yaml`):

```bash
python src/train.py --config config_heavy.yaml
```

CRUX can also be trained with the smaller "pico" micro-dataset to study scaling efficiency:

```bash
python src/train.py \
    --data-path data/MiniPile_DensityPico \
    --dataset Marcus2112/minipile_density-proportioned_pico \
    --num-steps 62500 \
    --batch-size 16 \
    --recursive-depth 4
```

Resume a run or train on multiple GPUs:

```bash
python src/train.py --resume-from results/light/best.pt
torchrun --nproc_per_node=2 src/train.py
```

### Benchmarking

Evaluate a trained checkpoint with `lm-eval`:

```bash
python bench.py --checkpoint results/light/best.pt --tasks arc_easy,hellaswag,winogrande --limit 100
```

### Inference

Generate text with real-time denoising visualization:

```bash
python generate.py "My name is" --checkpoint results/light/best.pt --num-tokens 5
```

Omitting `--checkpoint` uses an untrained model. The diffusion-step count and mask-token setting are inferred from the checkpoint.

## Context & References

1. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks* (arXiv:2309.17453). [arXiv](https://arxiv.org/abs/2309.17453).
2. Takehi, R., Clavié, B., Lee, S., & Shakir, A. (2025). *Fantastic (small) Retrievers and How to Train Them: mxbai-edge-colbert-v0 Tech Report* (arXiv:2510.14880). [arXiv](https://arxiv.org/abs/2510.14880).
3. MK2112. (2025). *MiniPile Density Dataset Series, derived using the MiniCorpus Framework*. [GitHub](https://github.com/MK2112/minicorpus).
4. Zhang, A. L., Kraska, T., & Khattab, O. (2025). *Recursive Language Models* (arXiv:2512.24601). [arXiv](https://arxiv.org/abs/2512.24601).
5. von Rütte, D., Fluri, J., Pooladzandi, O., Schölkopf, B., Hofmann, T., & Orvieto, A. (2025). *Scaling Behavior of Discrete Diffusion Language Models* (arXiv:2512.10858). [arXiv](https://arxiv.org/abs/2512.10858).
6. Arriola, M., Gokaslan, A., Chiu, J. T., Yang, Z., Qi, Z., Han, J., ... & Kuleshov, V. (2025). *Block diffusion: Interpolating between autoregressive and diffusion language models* (arXiv:2503.09573). [arXiv](https://arxiv.org/abs/2503.09573).
7. Jordan, K. (2024). Muon: An optimizer for hidden layers in neural networks. [Keller Jordan Blog](https://kellerjordan.github.io/posts/muon/).

## Citation

```bibtex
@software{theron2026crux,
  author = {TheronAI},
  title = {CRUX: A Nested Recursive Language Model with Discrete Diffusion},
  year = {2026},
  url = {https://github.com/TheronAI/crux},
  version = {0.0.2},
  license = {MIT}
}
```
