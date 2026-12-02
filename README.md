# Wren-Translate-270M (ELEJOAI)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24740679.svg)](https://doi.org/10.5281/zenodo.24740679)
[![License](https://img.shields.io/badge/License-Research%20Free%20%7C%20Commercial%20License-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Wren--Translate--270M--6L-yellow.svg)](https://huggingface.co/ELEJOAI/Wren-Translate-270M-6L)
[![Demo Space](https://img.shields.io/badge/🤗%20Demo-Gradio%20Space-teal.svg)](https://huggingface.co/spaces/ELEJOAI/Wren-Translate-270M-Demo)
[![Languages](https://img.shields.io/badge/Languages-70-green.svg)](#supported-languages-70-languages)
[![Zero Contamination](https://img.shields.io/badge/WMT24%2B%2B%20%2F%20FLORES%20Overlap-0.0%25-brightgreen.svg)](eval_results/audit_big70_v3_clean.json)

**70-Language On-Device Neural Machine Translation (270M params, 186.9 MB Mobile INT8 Pack, 30 ms iPhone / 65 ms Android) with Zero-Extra-Weight Hallucination & Omission Self-Check (`Wren-N1`).**

**面向手机端离线实时翻译的 70 语种 270M 模型（186.9 MB 端侧标准动态 int8、iPhone 30 ms / 安卓单中档核 65 ms），内置 0 MB 额外权重的幻觉/漏译自检（`Wren-N1`）。**

> **Official Benchmarks, Whitepaper, Standalone Inference Wrapper & Row-Level Prediction Artifacts by [ELEJOAI](https://elejoai.com)**  
> **Commercial Licensing & On-Device Mobile SDKs (iOS / Android / HarmonyOS)**: `x@elejoai.com`

---

## Highlights

- **100% Clean Commercial Corpus (`0.0%` Test-Set Overlap)**: Trained exclusively on **23,096,781** `commercial_ok` parallel pairs across **70 languages** (1,364 directions, 39.1% long paragraphs > 40 words) with **0 private/user rows**, **0 non-commercial rows**, and verified **`0 / 0 (0.0%)` exact normalized overlap** against Google `WMT24++` and `FLORES-200 devtest` ([audit receipt](eval_results/audit_big70_v3_clean.json)).
- **Google `WMT24++` (16 Languages, 15,360 Segs)**: **`76.40` COMET-22** (15-lang mean **`76.60` COMET-22 / `44.87` chrF++**), **beating 2.2× larger `NLLB-200-distilled-600M` (`73.77`) on 12/16 languages (`+2.63` COMET-22, `+4.36` chrF++)**, and **outperforming 12× larger `NLLB-200-3.3B` on 7/16 languages** (`en→zh +5.75`, `en→hi +3.47`, `en→is +2.77`, `en→ja +1.92`, `en→th +1.10`, `en→id +0.82`, `en→vi +0.29`) plus 15-lang chrF++ (`+0.82`).
- **`FLORES-200` Usual-12 & Full 298 Directions**: **`84.70` COMET-22 / `36.33` chrF++ / `25.68` BLEU** — beating `NLLB-600M` by **`+3.94` COMET-22** and matching 6.7× larger `Hy-MT2-1.8B` (`84.76` COMET-22, beating it in chrF++ `+0.90` & BLEU `+0.10`). Across 298 directions: `X→zh` (68 langs) **`28.67`** (`+4.13` vs `NLLB-600M`), `zh→X` (68 langs) **`41.56`** (`+2.54`), `NonHub-24` direct **`46.13`**.
- **Zero-Extra-Weight `HalOmi` Self-Check (`Wren-N1`)**: Reuses the translator's own unmodified 18-layer encoder (**0 MB extra weights, ~10 ms on iPhone**) to achieve **`0.9152` Hallucination AUROC** and **`0.8884` Omission AUROC** across 10 directions (1,537 human-annotated pairs), surpassing 1.2–2.2 GB external QE models (`LaBSE`, `BLASER-2 QE`, `SONAR`, `COMET-QE`).
- **True Mobile Efficiency**: Decoupled 18L-encoder + 6L-merged-attention-decoder (`137.4 MB`) + single `mmap` shared int8 embedding (`49.54 MB` for `zh/en/ug`, 256 byte-fallback zero `<unk>`) = **`186.94 MB`** (standard opset 17 / IR 9 int8 for iOS, Android, and HarmonyOS). Verified on real hardware at **29.6–34.3 ms** (iPhone 15 Pro, 1T) and **64–73 ms** (Samsung Galaxy S23 Ultra, single mid-core Cortex-A715).

![On-Device Pareto Frontier](figures/fig2_pareto_efficiency.svg)

---

## Model Family

| Model | Params | Architecture | Mobile INT8 Pack | WMT24++ (16L COMET-22) | FLORES-12 (COMET-22) | HalOmi N1 (Hall / Omit) | Status |
|---|---:|---|---:|---:|---:|---:|---|
| **`Wren-Translate-270M-6L`** | 270M | 18L Enc + 6L Dec | 186.94 MB | **76.40** | **84.70** | **0.9152 / 0.8884** | ✅ Released |
| `Wren-Translate-330M-12L` | ~330M | 18L Enc + 12L Dec | ~220 MB | _TBD (training)_ | _TBD_ | _TBD_ | ⏳ Training |

---

## Quickstart

```bash
pip install torch transformers sentencepiece
```

```python
from wren_infer import WrenTranslator

tr = WrenTranslator("ELEJOAI/Wren-Translate-270M-6L")

res = tr.translate(
    "On-device neural machine translation works offline with zero cloud latency.",
    src_lang="en",
    tgt_lang="zh",
    num_beams=4,
    verify=True,  # Zero-extra-weight Wren-N1 hallucination & omission self-check
)
print(res["translation"])
print(res["n1_self_check"])
```

---

## Benchmark Results

### 1. Google `WMT24++` (16 Core Languages, 15,360 Clean Segments, `beam=4`)

![WMT24++ Delta vs NLLB-600M](figures/fig3_wmt24pp_delta.svg)

| Model | Params | 16-Lang COMET-22 | 15-Lang COMET-22 | 15-Lang chrF++ | 15-Lang BLEU |
|---|---:|---:|---:|---:|---:|
| `NLLB-200-distilled-600M` | 600M (2.2×) | 73.77 | 74.09 | 40.51 | 19.27 |
| **`Wren-Translate-270M-6L`** | **270M** | **76.40** (`+2.63`) | **76.60** (`+2.51`) | **44.87** (`+4.36`) | **21.73** (`+2.46`) |
| `NLLB-200-3.3B` | 3.3B (12×) | 76.84 | 77.26 | 44.05 | 22.41 |
| `Hy-MT2-1.8B` | 1.8B (6.7×) | N/A (no `is`) | 84.10 | 47.58 | 23.98 |
| `Hy-MT3-7B-FP8` | 7B (26×) | 84.05 | 84.27 | 50.91 | 28.50 |

> Full row-level predictions for independent verification: [`eval_results/wmt24pp_b4.jsonl.gz`](eval_results/wmt24pp_b4.jsonl.gz) | [`eval_results/wmt24pp_comet.json`](eval_results/wmt24pp_comet.json)

### 2. `FLORES-200` Usual-12 (COMET-22) & Full 298 Directions (chrF++)

![FLORES-200 298-Dir Progress](figures/fig4_flores298_progress.svg)

| Model | Params | FLORES-12 COMET-22 | FLORES-12 chrF++ | FLORES-12 BLEU | `X→zh` (68) | `zh→X` (68) | `en→X` (68) | `NonHub-24` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NLLB-200-distilled-600M` | 600M | 80.76 | 33.70 | 22.61 | 24.54 | 39.02 | 51.30 | — |
| **`Wren-Translate-270M-6L`** | **270M** | **84.70** | **36.33** | **25.68** | **28.67** | **41.56** | **51.12** | **46.13** |
| `Hy-MT2-1.8B` | 1.8B | 84.76 | 35.43 | 25.58 | 37 langs | 37 langs | 37 langs | — |
| `Hy-MT2-7B` | 7B | 87.03 | 38.45 | 27.30 | — | — | — | — |

> Full row-level predictions: [`eval_results/flores12_b4.jsonl.gz`](eval_results/flores12_b4.jsonl.gz) | [`eval_results/flores12_comet.json`](eval_results/flores12_comet.json) | [`eval_results/flores_274_chrf.json`](eval_results/flores_274_chrf.json)

### 3. `HalOmi` Zero-Retrain Hallucination & Omission Detection (10 Directions, 1,537 Rows)

![HalOmi AUROC](figures/fig1_halomi_auroc.svg)

| Method | Extra Weights | Hallucination AUROC | Omission AUROC |
|---|---:|---:|---:|
| `COMET-QE` | ~2.2 GB | 0.8696 | 0.6959 |
| `SONAR` | ~1.2 GB | 0.8659 | 0.8607 |
| `BLASER-2 QE` | ~1.5 GB | 0.8860 | 0.8382 |
| `LaBSE` | ~1.8 GB | 0.8895 | 0.8239 |
| **`Wren-N1` (`Wren-270M-6L`)** | **0 MB** | **0.9152** 🏆 | **0.8884** 🏆 |

> Full 1,537-row submission TSV (verified `0.9154` hall / `0.8887` omit in FP32): [`eval_results/halomi_wren_m6_b1_6l_scores.tsv`](eval_results/halomi_wren_m6_b1_6l_scores.tsv) | Detailed report: [`docs/halomi_n1_submission_m6.md`](docs/halomi_n1_submission_m6.md)

---

## Repository Structure

| Path | Description |
|---|---|
| [`wren_infer.py`](wren_infer.py) | Standalone 70-language inference & zero-extra-weight `Wren-N1` verifier |
| [`docs/Wren-Translate-270M-Technical-Report.pdf`](docs/Wren-Translate-270M-Technical-Report.pdf) | Official Technical Report PDF ([DOI: 10.5281/zenodo.24740679](https://doi.org/10.5281/zenodo.24740679)) |
| [`docs/wren_translate_m6_whitepaper.md`](docs/wren_translate_m6_whitepaper.md) | Technical whitepaper (Chinese) |
| [`docs/halomi_n1_submission_m6.md`](docs/halomi_n1_submission_m6.md) | HalOmi zero-retrain self-check submission report |
| [`eval/`](eval/) | Official `WMT24++` / `FLORES-12` evaluation harness and chart generator |
| [`eval_results/`](eval_results/) | Verified metric JSONs, decontamination audit (`0.0%`), HalOmi TSV, and compressed row-level predictions |
| [`hf_space/`](hf_space/) | Ready-to-deploy Gradio interactive demo app |
| [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE) | Model License Agreement (Research/Benchmarking Free; Commercial License Required) & Gemma Attribution |

---

## Supported Languages (70 Languages)

`af, ar, az, be, bg, bn, bs, ca, ceb, cs, cy, da, de, el, en, es, et, eu, fa, fi, fr, gl, gu, he, hi, hr, hu, id, is, it, ja, ka, kk, km, ko, lo, lt, lv, mk, mn, mr, ms, mt, my, nb, ne, nl, pa, pl, pt, ro, ru, sk, sl, sq, sr, sv, sw, ta, te, th, tl, tr, ug, uk, ur, uz, vi, yue, zh`.

---

## Citation

```bibtex
@misc{zou2026wrentranslate270m,
  author       = {Zou, Dingyuan and Feng, Xianwei and Zhang, Xiao and Yang, Chao},
  title        = {Wren-Translate-270M: On-Device 70-Language Neural Machine Translation and Zero-Retrain Hallucination/Omission Self-Check},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0-m6},
  doi          = {10.5281/zenodo.24740679},
  url          = {https://doi.org/10.5281/zenodo.24740679}
}
```

---

## License & Commercial Inquiries

- **Research, Benchmarking & Non-Commercial Evaluation**: **Free** under [`LICENSE`](LICENSE).
- **Commercial Use**: Requires a separate written commercial license from **ELEJOAI** (<https://elejoai.com> | `x@elejoai.com`), including access to our **186.9 MB mobile INT8 packs** and C++ SDKs for iOS, Android, and HarmonyOS.
- **Google Gemma Terms of Use**: Wren-Translate is a modified Model Derivative built upon Google's **T5Gemma 2**. All use and distribution remain subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). See [`NOTICE`](NOTICE) and [`LICENSE_NOTICE.md`](LICENSE_NOTICE.md).
