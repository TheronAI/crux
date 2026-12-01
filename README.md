# CRUX: Nested Recursive Discrete Diffusion

CRUX is a parameter-efficient looped text generation Transformer using Discrete Diffusion.<br>
It applies nested weight sharing, meaning that an outer loop of shared transformer layers contains an inner loop of gated recursive processing.
CRUX-Light has $\sim 66\ \text{M}$ total parameters ($\sim 7.9\ \text{M}$ excluding the tied token embedding) and CRUX-Heavy $\sim 75\ \text{M}$ ($\sim 16.2\ \text{M}$ non-embedding).

There also exists a parameter-matched ablation ($4$ plain layers with a narrower FFN, no recursion).<br>
CRUX-Heavy uses ten unique sequential layers with a single recursion pass at the midpoint (no outer weight sharing).<br>
CRUX-Light instead loops one shared middle block 12 times with a 6-step inner recursion, trading unique parameters for repeated computation. It is not merely a scaled-down Heavy.

```mermaid
flowchart TB
    subgraph Core["Looped Core (Shared Weights)"]
        direction TB
        L_In["x_in"] --> SharedLayer["Shared Transformer Layer"]
        
        subgraph Inner["Nested Recursion (6x)"]
            direction TB
            R_In["Gated Transform"] --> R_Loop["Recurrent Refinement"]
            R_Loop -- "Next step" --> R_In
        end

        SharedLayer --> R_In
        R_Loop --> L_Out["x_next"]
        L_Out -- "Repeat 12x" --> L_In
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

### Training

Training downloads the Qwen3-8B tokenizer and **streams** `codelion/sutra-1B` by default. It holds out `--val-docs` (500) documents for validation.
Run the Light model with the defaults in `config.yaml`:

```bash
python src/train.py
```

Select another variant with `--config` (`config.yaml`, `config_heavy.yaml`, or `config_ablation.yaml`).
Point `--dataset` at another streamed dataset to study scaling (e.g. the smaller Sutra-10M):

```bash
python src/train.py \
    --dataset codelion/sutra-10M \
    --streaming \
    --num-steps 62500 \
    --batch-size 16
```

Resume a run or train on multiple GPUs:

```bash
python src/train.py --resume-from results/light/best.pt
torchrun --nproc_per_node=2 src/train.py
```

### Benchmarking

Evaluate a trained checkpoint with `lm-eval`:

```bash
python bench.py --checkpoint results/light/best.pt --config config.yaml --output-dir bench/light
```

### Inference

Generate text with real-time denoising visualization:

```bash
python generate.py "My name is" --checkpoint results/light/best.pt --num-tokens 5
```

## Context & References

1. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks* (arXiv:2309.17453). [arXiv](https://arxiv.org/abs/2309.17453).
2. Takehi, R., Clavié, B., Lee, S., & Shakir, A. (2025). *Fantastic (small) Retrievers and How to Train Them: mxbai-edge-colbert-v0 Tech Report* (arXiv:2510.14880). [arXiv](https://arxiv.org/abs/2510.14880).
3. Zhang, A. L., Kraska, T., & Khattab, O. (2025). *Recursive Language Models* (arXiv:2512.24601). [arXiv](https://arxiv.org/abs/2512.24601).
4. von Rütte, D., Fluri, J., Pooladzandi, O., Schölkopf, B., Hofmann, T., & Orvieto, A. (2025). *Scaling Behavior of Discrete Diffusion Language Models* (arXiv:2512.10858). [arXiv](https://arxiv.org/abs/2512.10858).
5. Arriola, M., Gokaslan, A., Chiu, J. T., Yang, Z., Qi, Z., Han, J., ... & Kuleshov, V. (2025). *Block diffusion: Interpolating between autoregressive and diffusion language models* (arXiv:2503.09573). [arXiv](https://arxiv.org/abs/2503.09573).
6. Jordan, K. (2024). Muon: An optimizer for hidden layers in neural networks. [Keller Jordan Blog](https://kellerjordan.github.io/posts/muon/).
7. Sharma, A. (2026). *Scaling Pedagogical Pre-training: From Optimal Mixing to 10 Billion Tokens* (Sutra datasets/framework). [Hugging Face blog](https://huggingface.co/blog/codelion/scaling-pedagogical-pretraining-10-billion-tokens) · [Sutra-1B](https://huggingface.co/datasets/codelion/sutra-1B).
8. Keller Jordan et al. *modded-nanogpt speedrun* (Polar Express, QK-Norm, ReLU^2, cautious weight decay). [GitHub](https://github.com/KellerJordan/modded-nanogpt).
9. Yang, A., et al. (2025). *Qwen3 Technical Report* (arXiv:2505.09388). [arXiv](https://arxiv.org/abs/2505.09388).
10. EleutherAI. *lm-evaluation-harness*. [GitHub](https://github.com/EleutherAI/lm-evaluation-harness).

## Citation

```bibtex
@software{theron2026crux,
  author = {TheronAI},
  title = {CRUX: A Nested Recursive Language Model with Discrete Diffusion},
  year = {2026},
  url = {https://github.com/TheronAI/crux},
  license = {MIT}
}
```
