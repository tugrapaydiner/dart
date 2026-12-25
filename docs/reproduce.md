# Run DART v0.4

[Results](../README.md) · [CPU measurements](#cpu-measurements)

## Quick start

From the checkout in a fresh Python 3.10+ environment, install DART and check
the verifier with synthetic inputs. This check runs on CPU without model files.

```sh
python -m pip install .
dart --version
dart check --synthetic --seed 17
```

Version 0.4.0 reports 24 passing comparisons for seed 17.

## Check a local model

Replace `MODEL_DIR` with an existing Hugging Face directory for Supra-50M-Instruct.
Use FP32 weights in the supported Llama format. GGUF is unsupported.
Create `prompt.txt` with a short UTF-8 prompt and choose a new output filename.

```sh
dart calibrate --model "MODEL_DIR" --execution cpu_graph --prompt-file prompt.txt --out costs.json
dart check --model "MODEL_DIR" --execution cpu_graph --lookup-costs costs.json --reference-scores
```

Calibration measures verification costs for the selected backend. Passing
`--lookup-costs` selects adaptive lookup. Use the same backend for both steps.
The opt-in CPU graph uses eager attention and may fall back to eager execution
for unsupported calls. It currently depends on the deprecated PyTorch trace API.

The reference check compares full and cached Hugging Face scores before
decoding each prompt. Investigate any disagreement before benchmarking.
After a clean check, use the same model, settings and cost table for timing.

```sh
dart bench --model "MODEL_DIR" --execution cpu_graph --lookup-costs costs.json --compare-policies
```

Keep generated reports and calibration files local. These commands run fresh
checks and comparisons on the CLI's validation inputs.

## CPU measurements

The [README](../README.md) summarizes development runs on Supra-50M-Instruct
with batch size one, FP32 and eager attention. Each comparison used eight
previously seen prompts, 361 generated tokens and one warm-up per method
and prompt. We reversed the order for the second of two measured passes.

- **Time** is the mean of eight per-prompt median wall times. It includes
  prompt processing, drafting and verification. Loading, graph preparation
  and calibration are excluded.
- **Comparisons** use v0.4 snapshots `09d5f99` (one thread) and `77caf56`
  (two threads). Each run compared adaptive and fixed-eight lookup on the CPU
  graph against v0.3 fixed-four lookup (`de1ba72`) in a separate process and
  an experimental same-model neural drafter. The neural control is unavailable
  in the package. The runs cannot isolate the effect of thread count.
- **Prompt wins** count strictly lower median times for adaptive lookup on the
  same eight prompts. Shading marks a majority of wins. The percentages compare
  mean times before rounding. The smallest win over v0.3 was 0.02 ms.
- **Tokens per call** uses the one-thread run. Prefill produced one token per
  prompt, leaving 353 tokens for the decode loop. For each method, divide 353
  by its total verification calls. The line chart shows the fraction of those
  calls that committed at least the indicated number of tokens. The output
  breakdown groups calls by how many tokens they emitted and adds up the
  tokens in each group. Each method contributes 353 tokens.
- **Planner choices** count one-thread verification calls on 16 cases. Only
  the eight primary prompts contribute to the timed comparison.
- **Branching** uses a separate one-thread run at `4d9f472`. Removing tree
  prices left the planner, verifier and other prices unchanged. Calls exclude
  prefill. Row totals include one pending input per call and every draft node.
  Six prompts improved and two slowed down. Mean latency fell by 3.15 ms.
- **Numerics** use 16 development cases including the eight timed prompts.
  Each configuration checked 668 generated tokens against full and incremental
  references, with absolute tolerance `1e-5` and relative tolerance `1e-4`
  for scores. Workers requested `MKL_CBWR=AVX2,STRICT` before importing PyTorch.
  Both strict configurations matched all generated IDs and stopping decisions.
  Other CPU settings produced score differences beyond tolerance even when the
  winning tokens matched. The two-thread study used the Python API. The CLI
  uses one CPU thread.

These pilots have no held-out confirmation or independent reproduction.
The CLI comparisons use public controls and will differ from the historical runs.
