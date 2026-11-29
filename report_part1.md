# EN4554 Assignment 1 — Part 1: Does DoRA's magnitude–direction decoupling hold in a small VLM and its vision encoder?

## 1. Central claim of the paper

DoRA (Liu et al., 2024) argues that LoRA falls short of full fine-tuning (FT) because it updates a weight's **magnitude and direction together (they are coupled)**. Splitting each pretrained weight into a trainable magnitude vector $m$ and a direction $V/\|V\|_c$, and adapting only the direction with LoRA, makes the update behave more like FT. This raises accuracy at no extra inference cost.

## 2. Concept translated, and the evidence for it in the paper

**Concept: the ΔM–ΔD learning pattern (DoRA §3.2, Fig. 2).** For each adapted weight $W$, the paper measures how far the magnitude moves, $\Delta M = \frac1k\sum_n |m^n_t - m^n_0|$, and how far the direction moves, $\Delta D = \frac1k\sum_n (1-\cos(W^n_t, W^n_0))$, over all layers and several training checkpoints. Fig. 2 plots ΔD against ΔM:
- **FT** has a **negative** slope: large direction changes come with small magnitude changes, and the other way round.
- **LoRA** has a clearly **positive** slope: magnitude and direction grow together, which the paper calls a lack of fine-grained learning capacity.
- **DoRA** has a **negative** slope, like FT.

The paper links this pattern to accuracy. DoRA beats LoRA on commonsense reasoning (Table 1), on image/video-text tasks, and across ranks, with the biggest margins at low rank.
This analysis was run on the **query matrices of VL-BART**, a seq2seq model that receives features from a frozen CLIP backbone. So the paper never looked at how a **vision encoder itself** adapts, and never used a modern decoder-only VLM.

## 3. Translated hypothesis

In SmolVLM-256M fine-tuned for VQA, with adapters in **both** the SigLIP vision encoder and the language decoder:
- **H1 (pattern):** ΔM and ΔD correlate **negatively** for FT and DoRA and **positively** for LoRA, **in both towers**.
- **H2 (consequence):** at equal rank DoRA reaches higher VQA accuracy than LoRA, and the gap widens at lower rank (r = 2 vs r = 8).

**Claim-tied metrics.**
- **Correlation:** Pearson $r(\Delta D, \Delta M)$ and the regression slope, for each method × tower (vision/text) × projection (q/v).
  - *Pooled:* over all (layer × checkpoint) points, as in the paper's Fig. 2.
  - *Within-checkpoint:* across layers at each checkpoint, then averaged. Both ΔM and ΔD grow with training step, which biases the pooled r towards positive; the within-checkpoint version removes that shared time trend.
- **Magnitude share** ΔM/ΔD, compared within a tower.
- **Accuracy gap:** DoRA − LoRA at r = 8 and r = 2 (for H2).

## 4. Experimental setup

| Item | Choice (justification) |
|---|---|
| Model | `HuggingFaceTB/SmolVLM-256M-Instruct` (256.5M params). It pairs a SigLIP-B/16 vision encoder (12 layers) with a SmolLM2-135M decoder (30 layers) and is trained for VQA. Image splitting is turned off, so each image is one 512 px tile = 64 visual tokens. |
| Data | VQAv2 **validation** questions from `merve/vqav2-small`, parquet shard 0 (3,062 QA pairs). Shuffled with seed 42 → **2,500 train / 500 test**, disjoint. Test mix: 262 other, 171 yes/no, 67 number. Short, open answers make exact match reliable, and the answer types show which skill changed. |
| Prompt / loss | `<image> {question} Answer with a single word or short phrase.` Cross-entropy only on the answer tokens; prompt and image tokens are masked. |
| Methods | Zero-shot · **FT** (all params, lr 1e-5) · **LoRA** and **DoRA** (`peft`, `use_dora=True`) on q, k, v, o in both towers, α = 2r, dropout 0.05, lr 2e-4, r = 8 (main) and r = 2. DoRA uses the same lr as LoRA, as in the paper. |
| Training | 2 epochs (626 steps), batch 8, AdamW, 6 % warm-up + cosine decay, fp16 autocast with gradient scaling (T4 has no bf16), grad-clip 1.0, seed 42, one run per setting. About 25 min per run on a T4. |
| ΔM/ΔD analysis | The effective weight (LoRA: $W_0+sBA$; DoRA: $m\,\frac{W_0+sBA}{\|W_0+sBA\|}$) of every **q_proj and v_proj**, snapshotted at 4 evenly spaced checkpoints and computed in float64. Norms are per output neuron, as in the official DoRA code and `peft`. That gives 12 × 4 = 48 points per vision panel and 30 × 4 = 120 per text panel. |
| Accuracy metric | VQA exact match after normalisation (lower-case, punctuation and articles removed, number words → digits) against the consensus answer, also broken down by answer type. |

## 5. Results and interpretation

**Table 1 — ΔM–ΔD correlation (claim-tied metric).** Each cell gives pooled r / within-checkpoint r. The paper predicts **FT < 0, LoRA > 0, DoRA < 0**.

| Run | vision q | vision v | text q | text v |
|---|---|---|---|---|
| FT | **−0.14 / −0.72** | 0.88 / 0.79 | 0.00 / **−0.22** | 0.04 / 0.00 |
| LoRA r=8 | **0.59** / −0.27 | **0.74 / 0.37** | **0.64 / 0.62** | −0.06 / −0.10 |
| DoRA r=8 | 0.92 / 0.72 | 0.50 / **−0.44** | 0.58 / 0.56 | **−0.11 / −0.18** |
| LoRA r=2 | **0.85 / 0.80** | **0.92 / 0.91** | **0.43 / 0.40** | −0.16 / −0.20 |
| DoRA r=2 | 0.72 / 0.48 | 0.75 / 0.65 | 0.42 / 0.39 | **−0.02 / −0.06** |

Bold marks values with the sign the paper predicts.

![Figure 1](figures/fig_md_q.png)
**Figure 1** — ΔD vs ΔM for the **query** projections (the matrix the paper analysed). Columns are FT / LoRA r=8 / DoRA r=8; rows are the vision and text towers. Points are coloured by training step, with a regression line. (`fig_md_v.png` gives the same plot for value projections.)

**Table 2 — VQAv2 test subset (n = 500), exact-match accuracy (%), baseline vs adapted.**

| Run | Trainable params | Overall | yes/no (171) | number (67) | other (262) |
|---|---|---|---|---|---|
| Zero-shot (baseline) | 0 | 32.8 | 19.9 | 37.3 | 40.1 |
| FT | 256.5M | 48.6 | **66.7** | 37.3 | 39.7 |
| LoRA r=8 | 1.51M | 50.0 | 64.3 | **46.3** | 41.6 |
| DoRA r=8 | 1.59M | 50.4 | 66.1 | 44.8 | 41.6 |
| LoRA r=2 | 0.38M | 50.8 | 65.5 | 44.8 | **42.7** |
| DoRA r=2 | 0.46M | **51.0** | 65.5 | **46.3** | **42.7** |

**Interpretation.**
- **H1, language decoder — partly supported.**
  - The LoRA side reproduces: LoRA's query matrices show a clear positive coupling (r = 0.64 at r=8, 0.43 at r=2). FT shows none (pooled r = 0.00) and turns weakly negative once the time trend is removed (−0.22).
  - **DoRA does not reproduce FT's pattern.** Its text-q correlation (0.58 / 0.56) is almost the same as LoRA's.
  - The value projections show no separation for any method. In Fig. `fig_md_v`, their r is set by a single outlier layer with a large ΔD.
- **H1, vision encoder (new) — the FT–LoRA contrast is stronger here than in the decoder, but DoRA again does not follow FT.**
  - In the vision query matrices FT has the strongest negative coupling in the whole study (within-checkpoint r = −0.72), while LoRA is positive (pooled 0.59, and 0.80–0.85 at r=2).
  - DoRA is the *most* positive (0.92 / 0.72). Fig. 1 shows why: every DoRA layer's magnitude rises steadily with step, so ΔM and ΔD move together.
  - In the vision value matrices even FT is positive (0.88), so there the paper's FT pattern itself does not hold.
  - Overall, the "negative slope" is a property of FT on query weights here, not a general law. **DoRA's decomposition alone did not reproduce it** in this short, small-data regime (626 steps). With the magnitude vector at the same lr as LoRA, magnitude learning seems to track training time rather than trade off against rotation.
- **H2 — not supported (no measurable difference).** The DoRA − LoRA gap is **+0.4 points at r = 8** and **+0.2 points at r = 2**. The gap does not widen at low rank, and r = 2 is even slightly better than r = 8 for both methods.
  - With one seed and 500 questions the 95 % CI on each accuracy is about ±4.4 points, so these gaps are noise.
  - The low-rank advantage the paper reports for LLaMA-7B does not appear at this scale. This task seems to need very little adapter capacity: LoRA r=2, with 0.15 % of the parameters, already matches the r=8 runs.
- **Baseline vs adapted.**
  - Every adapted model gains about 16–18 points over zero-shot (32.8 → 48.6–51.0).
  - Almost all of the gain is on **yes/no** (19.9 → 64–67). Since exact match needs a bare "yes"/"no", this points to fine-tuning mainly teaching the answer format and calibrating yes/no, not new visual skills.
  - PEFT also improves **number** questions (37.3 → 45–46), whereas FT does not (37.3).
  - FT ends with a lower training loss (≈0.3 vs ≈0.45) but a lower test accuracy than every PEFT run, consistent with mild overfitting of 256M parameters to 2.5k examples.

**Bonus — vision-specific analysis.**

![Figure 2](figures/fig_depth_profile.png)
**Figure 2** — per-layer direction change ΔD at the final checkpoint, normalised per method, against relative depth.

**Magnitude share ΔM/ΔD (final, mean over layers).** Compare within a tower only, since row norms differ between the towers.

| Run | vision q | vision v | text q | text v |
|---|---|---|---|---|
| FT | 7.4 | 3.6 | 142 | 135 |
| LoRA r=8 | 1.8 | 1.1 | 28 | 30 |
| DoRA r=8 | 14.1 | 8.3 | 184 | 205 |

- **Where updates go.**
  - In the **vision encoder** the direction change is spread across *all* layers: every layer is at ≥ 0.67 of the maximum, with peaks at layers 0 and 2. LoRA and DoRA also put relatively more change into the *last* SigLIP layers (≈0.8) than FT (0.7), i.e. they adapt the high-level visual features that feed the connector.
  - In the **decoder**, by contrast, layer 0 dominates and most layers sit at 0.15–0.3 of it.
  - So VQA adaptation edits the vision encoder much more uniformly than the language model. A vision-side study is needed, not just the language-side one the paper ran.
  - LoRA and DoRA have almost identical depth profiles, as expected, because DoRA's direction update *is* a LoRA update.
- **Magnitude vs rotation.** The magnitude-share metric does support DoRA's motivation, even though the slope test does not:
  - **LoRA under-uses magnitude.** Its ΔM/ΔD is 3–5× smaller than FT's in both towers, which is the coupling the paper describes.
  - **DoRA restores it and overshoots.** Its share is 1.3–1.5× FT's in the decoder and **1.9–2.3× FT's in the vision encoder**.
  - So when given a separate magnitude vector, the vision tower leans most heavily on **re-scaling existing SigLIP features** (per-channel gains) rather than rotating them into new ones. This fits VQA on natural images, where the pretrained visual features are already good and mostly need re-weighting for the question.

**Limitations.**
- One seed, a 2.5k-example training set, 2 epochs, and exact match against the single consensus answer. The official VQA metric uses all 10 human answers, which this subset does not ship.
- The ΔM/ΔD correlations use only 48 (vision) or 120 (text) points, and some panels are driven by one outlier layer. Read them by sign and consistency, not by small differences.
- DoRA's magnitude vector used the same lr as LoRA. A lower magnitude lr, or longer training, might recover the paper's pattern.

## Reproducibility
Notebook `part1_dora_vlm.ipynb` (free Colab T4, about 2.5 h for all 6 settings, seed 42). Every run's results are cached as JSON on Google Drive (`EN4554_part1/`), so re-running the notebook after a disconnect resumes where it stopped.

**Reference.** S.-Y. Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, ICML 2024, arXiv:2402.09353.
