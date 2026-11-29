# EN4554 Assignment 1 — Part 2: LoRA fine-tuning a 0.5B LLM for tool calling

*Copy every `[[...]]` from `EN4554_part2/results.md` (written to your Google Drive by the notebook).*

**Setup.**
- **Model:** `Qwen2.5-0.5B-Instruct`, using its native tool chat template (`<tool_call>{json}</tool_call>`).
- **Tools (5):** `calculator`, `convert_units`, and three lookups over made-up data so the model cannot answer from memory: `get_weather`, `get_stock_price`, `get_calendar_events`.
- **Agent loop:** generate → parse `<tool_call>` → execute → append the result as a `tool` turn. It stops on a plain-text answer or after 3 steps.
- **Data:** generated from templates. **Train: 600 conversations** (5 × 100 tool requests + 100 no-tool requests: chit-chat, general knowledge, writing, including distractors that mention weather, stocks or units). **Test: 100 requests** (5 × 16 tool + 20 no-tool) built from **disjoint templates**: other phrasings, other date formats (e.g. "the 3rd of December", "12/03/2026"), other calculator wordings, and a separate no-tool question list. The test set also uses **held-out entities**: 8 cities, 6 companies and 9 calendar dates that never occur in training. Without this, the fine-tuned model memorised the fixed made-up database from the training answers and could "answer" without calling the tool; we saw this in a pilot run.
- **LoRA:** r = 16, α = 32, dropout 0.05 on all attention and MLP projections ([[ ]]M trainable params, [[ ]] % of the model). Loss is computed on assistant turns only: the tool-call turn and the final answer. 2 epochs, batch 8, lr 2e-4 with cosine decay, fp16 autocast, seed 42. Training took [[ ]] s on a T4.

**Results (test set, %).** Call validity and call accuracy are measured on the 80 tool requests, abstention on the 20 no-tool requests, and task success on all 100.

| Model | Call validity | Call accuracy | Abstention | Task success |
|---|---|---|---|---|
| Baseline (plain prompt) | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| Baseline + few-shot/rules prompt | [[ ]] | [[ ]] | [[ ]] | [[ ]] |
| **LoRA (plain prompt)** | [[ ]] | [[ ]] | [[ ]] | [[ ]] |

**Failure analysis.** Each failed test item gets one category, assigned by the first error in the chain: format → tool → arguments → use of the result.

| Category | Baseline | Few-shot | LoRA |
|---|---|---|---|
| wrong format (call attempted but unparseable / no tags) | [[ ]] | [[ ]] | [[ ]] |
| missed call (answered a tool request from "memory") | [[ ]] | [[ ]] | [[ ]] |
| wrong tool | [[ ]] | [[ ]] | [[ ]] |
| wrong argument (e.g. date format, ticker vs name, % expression) | [[ ]] | [[ ]] | [[ ]] |
| ignored tool result (correct call, wrong final answer) | [[ ]] | [[ ]] | [[ ]] |
| unnecessary call (no-tool request) | [[ ]] | [[ ]] | [[ ]] |
| **total** | [[ ]] | [[ ]] | [[ ]] |

- **Fixed by LoRA:** [[e.g. "most wrong-format and missed-call errors (n → n): the model now always emits the tagged JSON and calls the lookup tools instead of inventing a temperature"]].
- **Not fixed:** [[e.g. "wrong arguments on unseen date formats like '12/07/2026' …"]].
- **Introduced:** [[e.g. "k over-calls on no-tool questions that mention a tool topic, such as 'Explain what a share of stock represents'"]].
  Quote 2–3 concrete examples from the notebook's printed failures; the notebook prints at least 12 per model.

**Would a better prompt have been enough?** *[[Use the few-shot row. Example: "The rules/few-shot prompt recovered X of the Y points LoRA gained in call validity, so format errors are largely a prompting problem. It did not close the gap in argument accuracy and abstention, which need the input–output mapping learned from data. The longer prompt also costs ~400 extra tokens per call. For a 0.5B model, fine-tuning gives the robustness that prompting alone did not."]]*
