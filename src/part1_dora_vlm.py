# %% [markdown]
# # EN4554 Assignment 1 — Part 1: Does DoRA's magnitude/direction claim transfer to a VLM (and to its vision encoder)?
#
# **Paper:** DoRA — Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024).
#
# **Concept tested (DoRA §3.2, Fig. 2):** decompose each weight into magnitude $m=\|W\|$ (per output neuron) and
# direction $V/\|V\|$. Across layers and training steps, full fine-tuning (FT) shows a **negative** relation between the
# magnitude change $\Delta M$ and the direction change $\Delta D$, while LoRA shows a **positive** one (it can only scale
# magnitude and direction together). DoRA, which trains magnitude separately, recovers the FT-like **negative** pattern —
# and this is the paper's explanation of why DoRA learns better than LoRA, especially at low rank.
#
# **Translated hypothesis:** in SmolVLM-256M fine-tuned on VQAv2, (H1) FT and DoRA produce negative ΔM–ΔD correlations while
# LoRA produces a positive one, **in both the language decoder and the SigLIP vision encoder**; (H2) DoRA gives higher VQA
# accuracy than LoRA at the same rank, with a larger gap at lower rank.
#
# **Claim-tied metric:** Pearson correlation (and slope) between ΔM and ΔD over (layer × checkpoint) points, per method and per
# tower; VQA exact-match accuracy is secondary.
#
# Runtime: free Colab **T4**, ~45–60 min for everything (zero-shot + FT + LoRA r8 + DoRA r8 + LoRA r2 + DoRA r2). Seed 42.
# Results are saved to Google Drive after every run; re-running the notebook skips finished runs.

# %%
#!pip -q install "transformers>=4.51,<5" "peft>=0.15" accelerate datasets
#!pip -q uninstall -y torchao   # Colab ships an old torchao that makes recent peft refuse to build LoRA layers

# %%
import os, sys, re, json, math, random, time, string, gc
from collections import defaultdict
import numpy as np
import torch

SEED = 42
SMOKE = os.environ.get("SMOKE", "0") == "1"      # tiny CPU smoke test (local only)
USE_DRIVE = True
MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
N_TRAIN, N_TEST = (8, 6) if SMOKE else (2500, 500)
EPOCHS = 1 if SMOKE else 2
BATCH = 2 if SMOKE else 8
N_CKPT = 2 if SMOKE else 4                         # weight snapshots for the ΔM/ΔD analysis (evenly spaced)
RUN_RANK_SWEEP = True                              # adds LoRA r=2 and DoRA r=2 (≈ +12 min)

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()
DEVICE = "cuda" if (torch.cuda.is_available() and os.environ.get("FORCE_CPU", "0") != "1") else "cpu"
IN_COLAB = "google.colab" in sys.modules
OUT_DIR = "outputs_part1"
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_DIR = "/content/drive/MyDrive/EN4554_part1"
os.makedirs(OUT_DIR, exist_ok=True)
print("device:", DEVICE, "| out:", OUT_DIR, "| smoke:", SMOKE)

# %% [markdown]
# ## 1. Data: VQAv2 subset
# `merve/vqav2-small` is a 21,435-example subset of the **VQAv2 validation split** (fields: image, question,
# `multiple_choice_answer`). We download only its first parquet shard (3,062 examples, ~480 MB), shuffle it with seed 42 and
# take **2,500 for training and 500 for testing** (disjoint).

# %%
from datasets import load_dataset
SHARD = "data/validation-00000-of-00007.parquet"
if SMOKE:
    stream = load_dataset("merve/vqav2-small", data_files={"validation": SHARD}, split="validation", streaming=True)
    rows = list(stream.take(N_TRAIN + N_TEST))
    train_ds, test_ds = rows[:N_TRAIN], rows[N_TRAIN:]
else:
    ds = load_dataset("merve/vqav2-small", data_files={"validation": SHARD}, split="validation",
                      verification_mode="no_checks").shuffle(seed=SEED)
    train_ds = ds.select(range(N_TRAIN))
    test_ds = ds.select(range(N_TRAIN, N_TRAIN + N_TEST))
print("train", len(train_ds), "test", len(test_ds))

_NUMW = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
         "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ART = {"a", "an", "the"}
def norm_ans(s):
    s = str(s).lower().strip().split("\n")[0]
    s = s.replace("-", " ")
    s = "".join(ch for ch in s if ch not in set(string.punctuation) - {"."}).rstrip(".")
    s = re.sub(r"(?<!\d)\.(?!\d)", "", s)
    toks = [_NUMW.get(t, t) for t in s.split() if t not in _ART]
    return " ".join(toks).strip()

def ans_type(gold):
    g = norm_ans(gold)
    if g in ("yes", "no"): return "yes/no"
    if re.fullmatch(r"\d+(\.\d+)?", g): return "number"
    return "other"

from collections import Counter
print("test answer types:", Counter(ans_type(x["multiple_choice_answer"]) for x in test_ds))

# %% [markdown]
# ## 2. Model, processor, collators

# %%
from transformers import AutoProcessor, Idefics3ForConditionalGeneration
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.image_processor.do_image_splitting = False          # one 512px image -> 64 visual tokens (fast, fits T4 easily)
tokzr = processor.tokenizer
PROMPT = "{q} Answer with a single word or short phrase."

def load_model():
    if not SMOKE and DEVICE != "cuda":
        raise RuntimeError("Full training requires a CUDA GPU. Select a T4 GPU in Colab; set SMOKE=1 only for the CPU smoke test.")
    m = Idefics3ForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
    m.generation_config.do_sample = False
    return m

def user_msg(q):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(q=q)}]}]

def collate_train(batch):
    tokzr.padding_side = "right"
    imgs = [[ex["image"].convert("RGB")] for ex in batch]
    prompts = [processor.apply_chat_template(user_msg(ex["question"]), add_generation_prompt=True) for ex in batch]
    fulls = [processor.apply_chat_template(user_msg(ex["question"]) + [{"role": "assistant", "content": [
        {"type": "text", "text": ex["multiple_choice_answer"]}]}], add_generation_prompt=False) for ex in batch]
    enc = processor(text=fulls, images=imgs, return_tensors="pt", padding=True)
    penc = processor(text=prompts, images=imgs, return_tensors="pt", padding=True)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    for i in range(len(batch)):
        pl = int(penc["attention_mask"][i].sum())
        assert torch.equal(enc["input_ids"][i, :pl], penc["input_ids"][i, :pl]), "prompt is not a prefix of the full text"
        labels[i, :pl] = -100                      # loss only on the answer tokens (+ <end_of_utterance>)
    enc["labels"] = labels
    return enc

def collate_eval(batch):
    tokzr.padding_side = "left"
    imgs = [[ex["image"].convert("RGB")] for ex in batch]
    prompts = [processor.apply_chat_template(user_msg(ex["question"]), add_generation_prompt=True) for ex in batch]
    return processor(text=prompts, images=imgs, return_tensors="pt", padding=True), [ex["multiple_choice_answer"] for ex in batch]

NUM_WORKERS = 2 if (os.name != "nt" and not SMOKE) else 0
def loader(data, collate, bs, shuffle):
    g = torch.Generator(); g.manual_seed(SEED)
    return torch.utils.data.DataLoader(data, batch_size=bs, shuffle=shuffle, collate_fn=collate, num_workers=NUM_WORKERS, generator=g)

@torch.no_grad()
def evaluate(model, data, bs=32):
    model.eval(); preds, golds = [], []
    for enc, gold in loader(data, collate_eval, 4 if SMOKE else bs, False):
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = model.generate(**enc, max_new_tokens=10, do_sample=False)
        preds += [p.strip() for p in tokzr.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        golds += gold
    per_type = defaultdict(list)
    for p, g in zip(preds, golds): per_type[ans_type(g)].append(norm_ans(p) == norm_ans(g))
    res = {"acc": 100 * float(np.mean([norm_ans(p) == norm_ans(g) for p, g in zip(preds, golds)]))}
    res.update({f"acc_{k}": 100 * float(np.mean(v)) for k, v in per_type.items()})
    return res, list(zip(preds, golds))

# %% [markdown]
# ## 3. Magnitude / direction analysis (DoRA Eq. 5–6)
# For every attention **query** and **value** projection in the vision encoder (12 SigLIP layers) and the language decoder
# (30 layers) we compute, at each checkpoint $t$, the *effective* weight $W_t$ (for LoRA $W_0+sBA$; for DoRA
# $m\cdot\frac{W_0+sBA}{\|W_0+sBA\|}$) and
# $\Delta M_t=\frac1k\sum_n |m^n_t-m^n_0|$, $\Delta D_t=\frac1k\sum_n\big(1-\cos(W^n_t,W^n_0)\big)$,
# where $n$ runs over output neurons (rows; the norm used by the official DoRA code and by `peft`).

# %%
PROJ_RE = re.compile(r"(vision_model|text_model)\..*layers\.(\d+)\.self_attn\.(q_proj|v_proj)$")

def tracked_modules(model):
    out = {}
    for name, mod in model.named_modules():
        mt = PROJ_RE.search(name)
        if mt and (hasattr(mod, "base_layer") or isinstance(mod, torch.nn.Linear)):
            tower = "vision" if mt.group(1) == "vision_model" else "text"
            out[(tower, int(mt.group(2)), mt.group(3)[0])] = mod   # key: (tower, layer, 'q'|'v')
    return out

@torch.no_grad()
def effective_weight(mod):
    if hasattr(mod, "base_layer"):                       # peft LoRA / DoRA layer
        W = mod.base_layer.weight.float()
        A, B = mod.lora_A["default"].weight.float(), mod.lora_B["default"].weight.float()
        V = W + mod.scaling["default"] * (B @ A)
        if mod.use_dora.get("default", False):
            m = mod.lora_magnitude_vector["default"].weight.float()
            V = (m / V.norm(dim=1)).unsqueeze(1) * V
        return V
    return mod.weight.float()

@torch.no_grad()
def snapshot_reference(model):
    return {k: effective_weight(m).detach().cpu().clone() for k, m in tracked_modules(model).items()}

@torch.no_grad()
def md_stats(model, ref, step):
    rows = []
    for k, mod in tracked_modules(model).items():
        Wt, W0 = effective_weight(mod).cpu().double(), ref[k].double()
        dM = (Wt.norm(dim=1) - W0.norm(dim=1)).abs().mean().item()
        dD = (1 - torch.nn.functional.cosine_similarity(Wt, W0, dim=1)).mean().item()
        rows.append({"tower": k[0], "layer": k[1], "proj": k[2], "step": step, "dM": dM, "dD": dD})
    return rows

# %% [markdown]
# ## 4. Training runs: full FT, LoRA, DoRA (same data, seed, schedule)
# * Adapters on the attention projections (q, k, v, o) of **both** the SigLIP vision encoder and the SmolLM2 decoder.
# * LoRA/DoRA: lr 2e-4, alpha = 2r, dropout 0.05. FT: all 256M parameters, lr 1e-5.
# * 2 epochs, batch 8, AdamW, linear warm-up (6%) + cosine decay, fp16 autocast with grad scaling (T4 has no bf16).

# %%
from peft import LoraConfig, get_peft_model
TARGET_RE = r".*(vision_model|text_model)\..*\.(q_proj|k_proj|v_proj|o_proj|out_proj)$"

def train_run(method, rank=8):
    set_seed()
    model = load_model()
    ref = snapshot_reference(model)          # pre-trained weights W0
    if method in ("lora", "dora"):
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=TARGET_RE,
                         use_dora=(method == "dora"), bias="none")
        model = get_peft_model(model, cfg)
        lr = 2e-4
    else:
        lr = 1e-5
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    tag = method if method == "ft" else f"{method} r={rank}"
    print(f"[{tag}] trainable {n_train/1e6:.3f}M / {n_total/1e6:.1f}M")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    dl = loader(train_ds, collate_train, BATCH, True)
    total = EPOCHS * len(dl); warm = max(1, int(0.06 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    ckpts = set(int(round(total * (i + 1) / N_CKPT)) for i in range(N_CKPT))
    stats, losses, step, t0 = [], [], 0, time.time()
    model.train()
    for ep in range(EPOCHS):
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            losses.append(loss.item())
            if step % 25 == 0 or SMOKE:
                print(f"  step {step}/{total} loss {np.mean(losses[-25:]):.4f} ({time.time()-t0:.0f}s)")
            if step in ckpts:
                stats += md_stats(model, ref, step)
    train_time = time.time() - t0
    res, preds = evaluate(model, test_ds)
    print(f"[{tag}] {res}  (train {train_time:.0f}s)")
    out = {"method": method, "rank": rank if method != "ft" else None, "trainable_M": n_train / 1e6, "lr": lr,
           "train_time_s": train_time, "eval": res, "md_stats": stats, "losses": losses, "preds": preds[:50]}
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return out

def run_cached(name, fn):
    path = f"{OUT_DIR}/{name}.json"
    if os.path.exists(path) and not SMOKE:
        print(f"{name}: loaded cached result"); return json.load(open(path, encoding="utf-8"))
    r = fn(); json.dump(r, open(path, "w", encoding="utf-8")); return r

# %%
results = {}
def _zeroshot():
    m = load_model(); res, preds = evaluate(m, test_ds); del m; gc.collect(); torch.cuda.empty_cache()
    return {"method": "zero-shot", "eval": res, "preds": preds[:50]}
results["zeroshot"] = run_cached("zeroshot", _zeroshot)
print("zero-shot:", results["zeroshot"]["eval"])

# %%
results["ft"] = run_cached("ft", lambda: train_run("ft"))

# %%
results["lora_r8"] = run_cached("lora_r8", lambda: train_run("lora", 8))

# %%
results["dora_r8"] = run_cached("dora_r8", lambda: train_run("dora", 8))

# %%
if RUN_RANK_SWEEP:
    results["lora_r2"] = run_cached("lora_r2", lambda: train_run("lora", 2))
    results["dora_r2"] = run_cached("dora_r2", lambda: train_run("dora", 2))

# %% [markdown]
# ## 5. Results: ΔM–ΔD correlation (claim-tied metric) and VQA accuracy

# %%
import pandas as pd
import matplotlib.pyplot as plt

def corr_table(results):
    rows = []
    for name, r in results.items():
        if "md_stats" not in r: continue
        df = pd.DataFrame(r["md_stats"])
        for (tower, proj), g in df.groupby(["tower", "proj"]):
            if len(g) > 2 and g.dD.std() > 0 and g.dM.std() > 0:
                pr = float(np.corrcoef(g.dD, g.dM)[0, 1]); slope = float(np.polyfit(g.dD, g.dM, 1)[0])
            else:
                pr, slope = float("nan"), float("nan")
            # within-checkpoint correlation across layers (removes the common "both grow with time" trend)
            wr = [np.corrcoef(h.dD, h.dM)[0, 1] for _, h in g.groupby("step") if len(h) > 2 and h.dD.std() > 0 and h.dM.std() > 0]
            rows.append({"run": name, "tower": tower, "proj": proj, "pearson_r": pr, "slope": slope,
                         "within_ckpt_r": float(np.mean(wr)) if wr else float("nan"),
                         "mean_dM": g.dM.mean(), "mean_dD": g.dD.mean()})
    return pd.DataFrame(rows)

ct = corr_table(results)
pivot = ct.pivot_table(index="run", columns=["tower", "proj"], values="pearson_r").round(3)
pivot_w = ct.pivot_table(index="run", columns=["tower", "proj"], values="within_ckpt_r").round(3)
print("Pearson r between ΔD and ΔM over (layer x checkpoint) points (as in DoRA Fig. 2):\n", pivot.to_string())
print("\nWithin-checkpoint r (across layers, averaged over checkpoints):\n", pivot_w.to_string())
ct.to_csv(f"{OUT_DIR}/md_correlations.csv", index=False)

acc_rows = []
for name, r in results.items():
    e = r["eval"]
    acc_rows.append({"run": name, "trainable_M": round(r.get("trainable_M", 0), 3), "acc": round(e["acc"], 1),
                     "yes/no": round(e.get("acc_yes/no", float("nan")), 1), "number": round(e.get("acc_number", float("nan")), 1),
                     "other": round(e.get("acc_other", float("nan")), 1)})
acc_df = pd.DataFrame(acc_rows)
print("\nVQAv2 test subset (n=%d) exact-match accuracy (%%):\n" % len(test_ds), acc_df.to_string(index=False))

# %%
def fig_md(results, runs=("ft", "lora_r8", "dora_r8"), proj="q", fname="fig_md_q.png"):
    runs = [r for r in runs if r in results]
    fig, axes = plt.subplots(2, len(runs), figsize=(4.4 * len(runs), 8), squeeze=False, constrained_layout=True)
    for j, name in enumerate(runs):
        df = pd.DataFrame(results[name]["md_stats"])
        for i, tower in enumerate(["vision", "text"]):
            ax = axes[i, j]; g = df[(df.tower == tower) & (df.proj == proj)]
            sc = ax.scatter(g.dD, g.dM, c=g.step, cmap="viridis", s=14)
            if len(g) > 2 and g.dD.std() > 0:
                k, b = np.polyfit(g.dD, g.dM, 1); xs = np.linspace(g.dD.min(), g.dD.max(), 10)
                ax.plot(xs, k * xs + b, "r--", lw=1)
                ax.set_title(f"{name} | {tower} {proj}_proj\nr = {np.corrcoef(g.dD, g.dM)[0,1]:.2f}", fontsize=10)
            ax.set_xlabel("ΔD (direction change)"); ax.set_ylabel("ΔM (magnitude change)")
            ax.ticklabel_format(style="sci", scilimits=(-2, 2))
    fig.colorbar(sc, ax=axes, label="training step", shrink=0.6)
    plt.savefig(f"{OUT_DIR}/{fname}", dpi=150, bbox_inches="tight"); plt.show()

fig_md(results, proj="q", fname="fig_md_q.png")
fig_md(results, proj="v", fname="fig_md_v.png")

# %% [markdown]
# ### Bonus (vision-specific): where along the depth of each tower do the updates go?
# The original analysis only looked at the language side. Here we compare the per-layer direction change ΔD at the final
# checkpoint for the vision encoder vs. the language decoder (normalised depth 0→1), for each method.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, tower in zip(axes, ["vision", "text"]):
    for name in ["ft", "lora_r8", "dora_r8"]:
        if name not in results: continue
        df = pd.DataFrame(results[name]["md_stats"]); last = df.step.max()
        g = df[(df.tower == tower) & (df.step == last)].groupby("layer")[["dD", "dM"]].mean().reset_index()
        depth = g.layer / max(1, g.layer.max())
        ax.plot(depth, g.dD / g.dD.max(), marker="o", ms=3, label=name)
    ax.set_title(f"{tower} tower: ΔD per layer (final ckpt, normalised)"); ax.set_xlabel("relative depth"); ax.legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/fig_depth_profile.png", dpi=150); plt.show()

# DoRA-specific: what fraction of the change is "magnitude-only"? ratio ΔM/ΔD per tower
ratio = ct[ct.run.isin(["ft", "lora_r8", "dora_r8"])].assign(ratio=lambda d: d.mean_dM / d.mean_dD)
print(ratio.pivot_table(index="run", columns=["tower", "proj"], values="ratio").round(3).to_string())

# %%
with open(f"{OUT_DIR}/summary.md", "w", encoding="utf-8") as f:
    f.write(f"# Part 1 summary (seed {SEED}, train {len(train_ds)}, test {len(test_ds)})\n\n")
    f.write("## VQA accuracy\n\n" + acc_df.to_markdown(index=False) + "\n\n")
    f.write("## Pearson r(ΔD, ΔM) over layer x checkpoint points\n\n" + pivot.to_markdown() + "\n\n")
    f.write("## Within-checkpoint r(ΔD, ΔM) across layers (mean over checkpoints)\n\n" + pivot_w.to_markdown() + "\n\n")
    f.write("## Slopes\n\n" + ct.pivot_table(index="run", columns=["tower", "proj"], values="slope").to_markdown() + "\n")
print(open(f"{OUT_DIR}/summary.md", encoding="utf-8").read())
print("Example predictions (DoRA r8):", results["dora_r8"]["preds"][:15])
