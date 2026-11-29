# EN4554 Assignment 1 — LoRA module

| File | What it is |
|---|---|
| `part1_dora_vlm.ipynb` | Part 1: DoRA vs LoRA vs full fine-tuning on SmolVLM-256M (VQAv2 subset), with the magnitude/direction (ΔM–ΔD) analysis |
| `part2_tool_calling.ipynb` | Part 2: a tool-calling agent on Qwen2.5-0.5B-Instruct, a baseline, LoRA fine-tuning, metrics and failure analysis |
| `report_part1.md` | Part 1 report draft (≤ 3 pages). Fill in the `[[ ]]` from `EN4554_part1/summary.md` |
| `report_part2.md` | Part 2 write-up draft (≤ 1 page). Fill in the `[[ ]]` from `EN4554_part2/results.md` |
| `src/*.py` | The same code as plain scripts (the notebooks are generated from these) |

## How to run (free Colab)
1. Upload a notebook to Colab, then go to Runtime → Change runtime type → **T4 GPU**.
2. Run all cells (Runtime → Run all) and allow the Google Drive mount when asked.
3. Results go to `MyDrive/EN4554_part1/` and `MyDrive/EN4554_part2/`.
   - Part 1 caches each training run there, so after a disconnect just run all again and it carries on where it stopped.
   - If time is short in Part 1, set `RUN_RANK_SWEEP = False`. That skips the r=2 runs and saves about 12 min.

Expected time on a T4: Part 1 about 45–60 min, Part 2 about 20–30 min. Both use seed 42.
