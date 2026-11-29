# EN4554 Assignment 1 — Part 1: Does DoRA's magnitude–direction decoupling hold in a small VLM and its vision encoder?

*Fill-in rule: every `[[...]]` is a number to copy from `EN4554_part1/summary.md` (written to your Google Drive by the notebook). Paper facts marked (verify) should be checked against the DoRA paper before you submit.*

## 1. Central claim of the paper

DoRA (Liu et al., 2024) argues that LoRA falls short of full fine-tuning (FT) because it updates a weight's **magnitude and direction together (they are coupled)**. Splitting each pretrained weight into a trainable magnitude vector $m$ and a direction $V/\|V\|_c$, and adapting only the direction with LoRA, makes the update behave more like FT. This raises accuracy at no extra inference cost.

## 2. Concept translated, and the evidence for it in the paper

**Concept: the ΔM–ΔD learning pattern (DoRA §3.2, Fig. 2; verify).** For each adapted weight $W$, the paper measures how far the magnitude moves, $\Delta M = \frac1k\sum_n |m^n_t - m^n_0|$, and how far the direction moves, $\Delta D = \frac1k\sum_n (1-\cos(W^n_t, W^n_0))$, over all layers and several training checkpoints. Fig. 2 plots ΔD against ΔM:
- **FT** has a **negative** slope. Large direction changes come with small magnitude changes and the other way round.
- **LoRA** has a clearly **positive** slope. Magnitude and direction grow together, which the paper calls a lack of fine-grained learning capacity.
- **DoRA** has a **negative** slope like FT.

The paper links this to accuracy. DoRA beats LoRA on commonsense reasoning (Table 1), on VL tasks, and across ranks, with the biggest gains at low rank (rank-robustness figure; verify).
*Note (verify):* the paper ran this analysis on the query matrices of VL-BART, a seq2seq language model whose visual features come from a frozen CLIP backbone. So it never looked at how the **vision encoder itself** adapts, and it never used a modern decoder-only VLM.

## 3. Translated hypothesis

In SmolVLM-256M fine-tuned for VQA, with adapters in **both** the SigLIP vision encoder and the language decoder:
- **H1 (pattern):** across layers and checkpoints, ΔM and ΔD correlate **negatively** for FT and DoRA and **positively** for LoRA, **in both towers**.
- **H2 (consequence):** at equal rank DoRA reaches higher VQA accuracy than LoRA, and the gap widens at lower rank (r = 2 vs r = 8).

**Claim-tied metrics:** the Pearson correlation $r(\Delta D, \Delta M)$ and the regression slope over all (layer × checkpoint) points, computed separately for each method, tower (vision/text) and projection (q/v). For H2, the DoRA − LoRA accuracy gap at r = 2 and r = 8.

## 4. Experimental setup

| Item | Choice (justification) |
|---|---|
| Model | `HuggingFaceTB/SmolVLM-256M-Instruct` (256M params, ≤ 500M). It pairs a SigLIP-B/16 vision encoder (12 layers) with a SmolLM2-135M decoder (30 layers) and is trained for VQA. Image splitting is turned off, so each image is one 512 px tile = 64 visual tokens. |
| Data | VQAv2 **validation** questions from `merve/vqav2-small`, parquet shard 0 (3,062 QA pairs). Shuffled with seed 42 → **2,500 train / 500 test**, disjoint. Short, open answers make exact-match scoring reliable, and the yes/no, number and other answer types let us see what kind of skill changed. |
| Prompt / loss | `<image> {question} Answer with a single word or short phrase.` Cross-entropy only on the answer tokens; the prompt and image tokens are masked out. |
| Methods | Zero-shot · **FT** (all 256M params, lr 1e-5) · **LoRA** and **DoRA** (`peft`, `use_dora=True`) on q, k, v, o in both towers, α = 2r, dropout 0.05, lr 2e-4, ranks r = 8 (main) and r = 2. DoRA uses the same lr as LoRA, following the paper's protocol. |
| Training | 2 epochs, batch 8, AdamW, 6 % warm-up + cosine decay, fp16 autocast with gradient scaling (T4 has no bf16), grad-clip 1.0, seed 42, a single run per setting. |
| ΔM/ΔD analysis | The effective weight (LoRA: $W_0+sBA$; DoRA: $m\,\frac{W_0+sBA}{\|W_0+sBA\|}$) of every **q_proj and v_proj**, snapshotted at 4 evenly spaced checkpoints. Norms are per output neuron, as in the official DoRA code and `peft`. That gives 12 layers × 4 checkpoints = 48 points per vision panel and 30 × 4 = 120 per text panel. |
| Metric (secondary) | VQA exact match after normalisation (lower-case, punctuation and articles removed, number words → digits) against the consensus answer, also broken down by answer type. |

## 5. Results and interpretation

**Table 1 — ΔM–ΔD correlation (claim-tied metric).** Pearson r over (layer × checkpoint) points; slope sign in brackets.

| Run | vision q | vision v | text q | text v |
|---|---|---|---|---|
| FT | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| LoRA r=8 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| DoRA r=8 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| LoRA r=2 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| DoRA r=2 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |

**Figure 1** — `fig_md_q.png`: ΔD vs ΔM scatter for FT / LoRA / DoRA (columns) × vision / text tower (rows), coloured by training step, with a regression line (the paper's Fig. 2 rebuilt for a VLM).

**Table 2 — VQAv2 test subset (n = 500), exact-match accuracy (%), baseline vs adapted.**

| Run | Trainable params | Overall | yes/no | number | other |
|---|---|---|---|---|---|
| Zero-shot (baseline) | 0 | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| FT | 256M | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| LoRA r=8 | [[ ]]M | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| DoRA r=8 | [[ ]]M | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| LoRA r=2 | [[ ]]M | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| DoRA r=2 | [[ ]]M | [[ ]] | [[ ]] | [[ ]] | [[ ]] |

**Interpretation** (write 1–2 sentences for each bullet once the numbers are in):
- **H1, language decoder:** does LoRA show r > 0 while FT and DoRA show r < 0? If so, the paper's pattern carries over to a decoder-only VLM at 256M scale. *[[supported / not supported]]*
- **H1, vision encoder (new):** does the same sign pattern appear inside SigLIP? Compare how strong |r| is against the text tower. A weaker or reversed pattern in the vision tower would mean decoupling magnitude from direction matters less, or differently, for visual features. *[[ ]]*
- **H2:** DoRA − LoRA gap = [[ ]] points at r = 8 and [[ ]] points at r = 2. Does it grow at the lower rank, as the paper reports for LLMs? If the gaps are within ±1 point, say plainly that one seed and 500 test questions cannot resolve them (the 95 % CI is about ±4 points).
- **Baseline vs adapted:** every adapted model is compared with zero-shot. Say which answer type gained most; on VQAv2, adaptation usually shifts the answer format and the yes/no and number calibration.

**Bonus — vision-specific analysis.** `fig_depth_profile.png` shows the per-layer direction change ΔD at the final checkpoint against relative depth, for the vision encoder and the decoder. The printed ΔM/ΔD ratio shows how much of each tower's update is magnitude rather than rotation. *[[Describe: e.g. "In the vision tower, updates concentrate in the last layers for all methods, but only DoRA … ; in the decoder …". Does DoRA spend proportionally more on magnitude in the vision tower than in the decoder? A large magnitude share means re-weighting existing visual features (feature scaling) rather than learning new ones (rotation).]]*

**Limitations.** One seed, a 2.5k-example training set, 2 epochs, and exact match against the single consensus answer (the official VQA metric uses all 10 human answers, which this subset does not ship). ΔM/ΔD correlations at this scale can be noisy, so read the sign and the consistency across q/v and towers, not small differences.

## Reproducibility
Notebook `part1_dora_vlm.ipynb` (free Colab T4, about 45–60 min end to end, seed 42). Every run's results are cached as JSON on Google Drive, so after a disconnect, re-running the notebook resumes where it stopped.

**Reference.** S.-Y. Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, arXiv:2402.09353, 2024.
