# DART v0.2

[Back to the results](../README.md)

Run these commands from the repository root with the existing local target.

## Run

Use a local **HF-format Supra-50M-Instruct** folder as `MODEL_DIR`.
GGUF is unsupported. These commands require the [project dependencies](../pyproject.toml)
already installed; they do not download a model.

```sh
python -m pip install --no-build-isolation --no-deps .
dart --version
dart check --model "MODEL_DIR" --device cuda
dart bench --model "MODEL_DIR" --device cuda --warmup 1 --repeats 2
dart demo --model "MODEL_DIR" --device cuda
```

`--device cpu` selects CPU. Check correctness before timing.
Demo: `http://127.0.0.1:8400` · stop with Ctrl+C.
The two-repeat benchmark is a smoke run.

## Training & resume

```sh
dart corpus --model "MODEL_DIR" --out runs/corpus/pilot-v1
dart collect --model "MODEL_DIR" --corpus runs/corpus/pilot-v1 --split train --device cuda --max-storage-mib 32 --out runs/traces/train
dart train --model "MODEL_DIR" --traces runs/traces/train --device cuda --steps 200 --out runs/training/part
dart train --model "MODEL_DIR" --traces runs/traces/train --device cuda --steps 400 --resume runs/training/part/latest.pt --out runs/training/resumed
```

Use new output directories. `--steps` includes completed steps; resume with the
same target, traces, device and options. CPU/CUDA resume checks matched
uninterrupted training, including optimizer, RNG and losses.

```text
Corpus    train 192 │ validation 64 │ test 128
Families  disjoint across splits
Context   prompt + output + lookahead ≤ 1,024 tokens
Drafter   2,084,288 learned parameters
```
