# MeshingLLM

Reference implementation and reproducibility package for

> \*\*Trigonometric Projection Meshing with Certified Compression Budgets Reveals Where Reconstruction Fidelity Stops Predicting Usability\*\*

This repository contains the complete code, the held-out evaluation data, and every measured result behind the paper: the trigonometric projection meshing operator, its exact truncation identity, the closed-form fidelity-guaranteed budget allocation, the index-code accounting, the fidelity sweep over four model families, and the downstream evaluation (perplexity, sentiment classification, MMLU reasoning) for spectral truncation and five quantization baselines. The manuscript itself is **not** included.

\---

## 1\. What is in this repository

|Component|What it does|
|-|-|
|`meshing.py`|Core operator: 2-D DCT/DST transform, energy-prefix support selection, masked reconstruction, the exact truncation identity|
|`measure\_fidelity\_parallel.py`|Multi-process fidelity sweep over every target weight matrix (no GPU, no model instantiation)|
|`allocate\_budget.py`|Closed-form inversion of the identity into a fidelity-guaranteed support|
|`eval\_downstream.py`|Shared scoring machinery: perplexity, sentiment, completion-loss scoring of multiple-choice items|
|`repro\_v7/eval\_rep.py`|Extended evaluator: shuffle-seeded sampling, bootstrap CIs, quantization modes (RTN / NF4 / AWQ-style / outlier-aware / smooth-channel)|
|`repro\_v7/index\_code\_accounting.py`|Byte-level accounting of three index codes (varint / dense bit-map / gzip bit-map)|
|`measure\_baselines\*.py`|Uniform and state-of-the-art quantization baselines at matched bit budgets|
|`figures/\*.py`|Scripts that regenerate the paper figures (300 dpi PNG + vector PDF, Morandi palette)|
|`repro\_v7/run\_all.sh`|One-command driver: pre-flight gate, then the full sweep|
|`results/`|81 measured JSON files (four models, three tasks, five quantizers, three seeds)|
|`outputs/journal/`|Aggregated tables produced by the sweeps (fidelity, allocation, baselines, index codes)|

\---

## 2\. Repository structure

```
MeshingLLM/
├── meshing.py                      # operator + identity
├── measure\_fidelity\_parallel.py    # fidelity sweep (CPU, multi-process)
├── allocate\_budget.py              # closed-form allocation
├── eval\_downstream.py              # scoring primitives
├── eval\_service.py
├── measure\_baselines.py            # RTN / NF4 / INT-k baselines
├── measure\_baselines\_sota.py       # AWQ / smooth / outlier re-implementations
├── extract\_domain\_grads.py         # domain gradient for the AND control
├── verify\_identity\_multiscale.py   # multi-scale identity check
├── verify\_theorem\_offline.py
├── selftest\_measure\_fidelity.py    # dependency-free self-test
├── plot\_pareto.py                  # Pareto front figure
├── config.py
├── data/
│   ├── amazon/en\_electronics/test.jsonl        # 1,238 held-out reviews
│   └── mmlu\_business/professional\_accounting.jsonl   # 282 MMLU items
├── repro\_v7/
│   ├── run\_all.sh                  # main driver (gate / all / status)
│   ├── eval\_rep.py                 # downstream evaluator with CIs
│   ├── index\_code\_accounting.py    # index-code bytes
│   ├── run\_clean.sh                # 1.5B PPL (review-body) + 3-seed sentiment
│   ├── run\_3b\_clean.sh             # 3B arm
│   ├── run\_7b.sh                   # 7B arm
│   ├── dl\_run\_llama.sh             # Llama-3.2-1B arm
│   ├── summarize\_rep.py            # results -> markdown table
│   └── make\_tables.py
├── figures/
│   ├── make\_journal\_figs.py
│   ├── make\_journal\_figs2.py
│   ├── make\_journal\_figs3.py
│   └── make\_fig2\_multiscale.py
├── results/                        # measured JSON (see Section 7)
├── outputs/journal/                # aggregated CSV / markdown
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

\---

## 3\. Hardware and software requirements

**Tested configuration**

|Item|Value|
|-|-|
|GPU|1 × NVIDIA RTX 4090 (24 GB), driver 570.124.04, CUDA 12.4|
|CPU|20 logical cores (the fidelity sweep is CPU-bound and scales linearly with `--jobs`)|
|RAM|48 GB (1.5B/3B need \~8 GB; 7B needs \~32 GB during load)|
|Disk|\~40 GB if all four checkpoints are cached|
|OS|Linux (Ubuntu 22.04)|

**Software**

|Package|Version used|
|-|-|
|Python|3.10|
|PyTorch|2.6.0 + cu124|
|transformers|4.44.2|
|numpy / scipy|1.26 / 1.13|
|matplotlib|3.8|
|safetensors|0.4+|

The fidelity sweep has **no GPU and no model dependency**: it reads `safetensors` shards directly and needs only `numpy` + `scipy`. This is what makes the constructive part of the paper verifiable on a laptop.

> \*\*Note on transformers.\*\* `transformers ≥ 5.0` refuses to enable PyTorch unless `torch ≥ 2.4`. If your environment pins an older torch, install `transformers==4.44.2` in an isolated prefix (`pip install --no-deps --target ./tflegacy transformers==4.44.2 tokenizers==0.19.1`) and prepend it to `PYTHONPATH`.

\---

## 4\. Installation

```bash
git clone https://github.com/<your-account>/MeshingLLM.git
cd MeshingLLM

python -m venv .venv \&\& source .venv/bin/activate

# PyTorch first (match your driver; cu124 shown)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Sanity check (no model, no GPU needed):

```bash
python selftest\_measure\_fidelity.py      # -> ALL PASS
python repro\_v7/index\_code\_accounting.py --self-test   # -> PASS
```

\---

## 5\. Data

### 5.1 What is included

|File|Rows|Role|
|-|-|-|
|`data/amazon/en\_electronics/test.jsonl`|1,238|held-out reviews; 274 carry a review body long enough for perplexity, 220 for sentiment|
|`data/mmlu\_business/professional\_accounting.jsonl`|282|four-way multiple-choice reasoning|

Fields of the Amazon file: `review\_id, product\_id, reviewer\_id, stars, review\_body, review\_title, language, product\_category`.

**Perplexity is computed on `review\_body` only.** An earlier version of the pipeline concatenated every string field, which injects `review\_id` noise and inflates perplexity by about 23 %. All numbers in `results/` use the review-body convention.

### 5.2 Regenerating the data

The two files are derived from public sources:

* **Amazon Reviews 2023** (McAuley Lab), category *Electronics* — [https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Download the `Electronics` split, keep the fields listed above, and sample the held-out rows. The raw corpus (62 MB) is **not** redistributed here; only the 1,238 evaluated rows are.
* **MMLU**, subject *professional\_accounting* — [https://huggingface.co/datasets/cais/mmlu](https://huggingface.co/datasets/cais/mmlu). The 282 rows of the test split are included verbatim.

`data\_prep.py` contains the slicing logic used to build both files.

\---

## 6\. Models

Four public checkpoints are used. Download them once, outside the repository:

```bash
# HuggingFace mirror (fast in CN) or ModelScope
export HF\_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-1.5B   --local-dir models/Qwen2.5-1.5B
huggingface-cli download Qwen/Qwen2.5-3B     --local-dir models/Qwen2.5-3B
huggingface-cli download Qwen/Qwen2.5-7B     --local-dir models/Qwen2.5-7B
# Llama-3.2-1B is gated on the HF mirror; ModelScope mirrors it openly:
#   https://modelscope.cn/models/LLM-Research/Llama-3.2-1B
```

Expected layout:

```
models/
├── Qwen2.5-1.5B/   (config.json, model.safetensors, tokenizer\*)
├── Qwen2.5-3B/
├── Qwen2.5-7B/
└── Llama-3.2-1B/
```

All scripts take `--model-dir` / `MODEL\_DIR`, so any path works.

\---

## 7\. Reproducing the results

Everything below is idempotent: an output file that already exists is skipped.

### 7.1 Pre-flight gate (≈5 min)

```bash
cd MeshingLLM
MODEL\_DIR=/path/to/models/Qwen2.5-1.5B bash repro\_v7/run\_all.sh gate
```

Runs three cheap checks: the index-code self-test, a two-layer fidelity mini-sweep, and a 20-item downstream smoke test. **Do not start the full sweep until this passes.**

### 7.2 Full driver

```bash
MODEL\_DIR=/path/to/models/Qwen2.5-1.5B \\
nohup bash repro\_v7/run\_all.sh all > logs/repro.log 2>\&1 \&

bash repro\_v7/run\_all.sh status      # non-blocking progress
```

Outputs land in `results/repro\_v7/` (`aggregate\_full.json`, `index\_code.json`, `eval\_\*.json`, `PAPER\_TABLES.md`, `SUMMARY.txt`).

### 7.3 Individual steps

**Fidelity sweep (CPU only, every target matrix).**

```bash
python measure\_fidelity\_parallel.py \\
  --model-dir models/Qwen2.5-1.5B \\
  --taus 0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95,0.99 \\
  --grad-seeds 1000,1001,1002 \\
  --jobs 16 --out results/fid\_1p5b
```

The maximum deviation between the closed form and the measured fidelity should be at machine epsilon (≈1.8e-15). 196 matrices × 9 thresholds × 2 strategies ≈ 37 min on 12 processes.

**Budget allocation.**

```bash
python allocate\_budget.py --model-dir models/Qwen2.5-1.5B --fstar 0.80 0.90 0.95 0.99 0.999
```

**Downstream evaluation (GPU).**

```bash
# one configuration
python repro\_v7/eval\_rep.py --model models/Qwen2.5-1.5B --task ppl \\
  --jsonl data/amazon/en\_electronics/test.jsonl --limit 300 --shuffle-seed 0 \\
  --device cuda --out results/rep2/dense\_ppl.json

# three-seed sentiment with bootstrap CI
for s in 0 1 2; do
  python repro\_v7/eval\_rep.py --model models/Qwen2.5-1.5B --task sentiment \\
    --jsonl data/amazon/en\_electronics/test.jsonl --limit 220 --shuffle-seed $s \\
    --bootstrap 1000 --save-per-sample --device cuda --out results/rep/dense\_s220.json
done

# quantized arm
python repro\_v7/eval\_rep.py --model models/Qwen2.5-1.5B --task ppl \\
  --jsonl data/amazon/en\_electronics/test.jsonl --quant-mode rtn\_g128 \\
  --device cuda --out results/rep2/int4\_ppl.json
```

`--quant-mode` accepts `rtn\_g128`, `rtn\_pc`, `nf4`, `awq`, `outlier`, `smooth`. `--mask-tau` + `--mask-coeff-bits` apply spectral truncation.

**Index-code accounting (no model needed).**

```bash
python repro\_v7/index\_code\_accounting.py --self-test
python repro\_v7/index\_code\_accounting.py --model-dir models/Qwen2.5-1.5B --out results/index\_code.json
```

### 7.4 Per-model arms

|Model|Driver|Notes|
|-|-|-|
|Qwen2.5-1.5B|`repro\_v7/run\_clean.sh`|review-body PPL + 3-seed sentiment|
|Qwen2.5-3B|`repro\_v7/run\_3b\_clean.sh`|single run, 252 matrices|
|Qwen2.5-7B|`repro\_v7/run\_7b.sh`|single run, 196 matrices; mask ≈ 24 min per threshold|
|Llama-3.2-1B|`repro\_v7/dl\_run\_llama.sh`|download + evaluate, 112 matrices|

Each takes `M=` / `O=` environment overrides for the checkpoint and output directory.

### 7.5 Expected runtimes

|Step|Hardware|Time|
|-|-|-|
|Index-code self-test|CPU|< 5 s|
|Fidelity sweep, 196 matrices, 9 τ|12 CPU procs|\~37 min|
|Fidelity sweep, 252 matrices, 4 τ|12 CPU procs|\~18 min|
|PPL, one configuration|RTX 4090|0.5–3 min|
|Spectral PPL (includes mask)|RTX 4090 + CPU|5 min (1.5B), 24 min (7B)|
|Sentiment, one configuration|RTX 4090|< 1 min|

\---

## 8\. Viewing the results

Every JSON is one configuration:

```json
{
 "model": "...", "task": "ppl|sentiment|mmlu", "n": 300, "n\_eval": 274,
 "quant\_mode": null, "mask\_tau": 0.99, "mask\_coeff\_bits": 16,
 "mesh": {"n\_layers": 196, "density\_mean": 0.7336, "CR\_p": 1.363},
 "perplexity": 37.27, "elapsed\_sec": 1482.9
}
```

For sentiment/MMLU the record carries `accuracy`, `accuracy\_ci95`, `n\_correct` and (with `--save-per-sample`) `predictions` / `golds`.

Aggregate everything into one table:

```bash
python repro\_v7/summarize\_rep.py            # markdown to stdout
python repro\_v7/make\_tables.py --dir results # PAPER\_TABLES.md
```

Key aggregates already present:

|File|Content|
|-|-|
|`outputs/journal/fidelity/aggregate\_full.json`|per-layer ρ, F\_W, theorem gap for all 196 matrices|
|`outputs/journal/fidelity/pareto\_full.csv`|fidelity–compression Pareto front|
|`outputs/journal/identity\_multiscale.csv`|multi-scale verification residuals|
|`outputs/journal/budget\_allocation.csv`|F\* → τ → ρ → CR\_p → CR\_s|
|`outputs/journal/baselines\_sota.csv`|quantizer fidelity at matched bits|

\---

## 9\. Figures

```bash
cd figures
python make\_journal\_figs.py      # pipeline / framework schematics
python make\_journal\_figs2.py
python make\_journal\_figs3.py     # identity verification, budget curve
python make\_fig2\_multiscale.py
```

Outputs `figures\_journal/\*.png` at 300 dpi plus vector `.pdf`. All scripts are self-contained (data embedded or read from `results/`), and every text element is ≥13 pt with no in-figure caption, so the files can be dropped straight into a two-column layout.

\---

## 10\. Known conventions and pitfalls

1. **PPL uses `review\_body` only.** Do not concatenate other fields; the ID strings add ≈23 %.
2. **`n` vs `n\_eval`.** `n` is the number of rows sampled; `n\_eval` is how many survived the length filter. Report `n\_eval`.
3. **Mask computation dominates runtime** for 7B (\~24 min per threshold). The DCT is parallelised over 8 workers; set `DCT\_WORKERS=16` on a larger box.
4. **The 3B τ=0.95 and τ=0.99 sentiment accuracies are identical** (0.8742). This is a measurement, not a copy error: the two masks retain 55.1 % and 73.4 % of entries and perplexity differs by ×1.66, yet no classification decision changes.
5. **SOTA quantizers are re-implementations** from published descriptions, without activation calibration; the official kernels differ mainly in speed, not in weight fidelity.

\---

## 11\. Citation

```bibtex
@article{fan2026meshingllm,
  title  = {Trigonometric Projection Meshing with Certified Compression Budgets
            Reveals Where Reconstruction Fidelity Stops Predicting Usability},
  author = {Fan, Xiaohu and Xie, Qubo and Pang, Xuejiao and Liu, Guo and
            Zhao, Lixia and Wan, Junjie},
  year   = {2026},
  note   = {Manuscript under review}
}
```

See `CITATION.cff` for the machine-readable form.

## 12\. License

MIT — see `LICENSE`. The two data files are redistributed under the terms of their original sources (Amazon Reviews 2023 and MMLU); cite those datasets if you reuse them.

