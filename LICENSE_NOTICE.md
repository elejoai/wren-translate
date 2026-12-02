# License & Data Provenance Notice

## 1. Wren-Translate Model License (Research & Benchmarking Free; Commercial License Required)
Copyright © 2026 **ELEJOAI** (<https://elejoai.com> | `x@elejoai.com`).

- **Free for Research, Evaluation & Benchmarking**: Academic research, leaderboard evaluation (`WMT`, `WMT24++`, `FLORES-200`, `HalOmi`), reproducibility verification, and personal non-commercial testing are freely permitted under [`LICENSE`](LICENSE).
- **Commercial License Required**: Any commercial product integration, mobile/desktop SDK deployment, paid API/SaaS hosting, hardware pre-installation, or commercial redistribution requires a separate written commercial license from **ELEJOAI** (`x@elejoai.com`).
  - Commercial packages also include our decoupled **186.9 MB mobile INT8 ONNX packs** (iOS / Android / HarmonyOS) and C++ NEON SDOT inference SDK.

## 2. Base Model Compliance (Google Gemma Terms of Use)
**Wren-Translate** is a modified Model Derivative built upon Google's **T5Gemma 2** (`google/t5gemma-2-270m-270m`).
All use and redistribution (both non-commercial and commercially licensed) remain strictly subject to:
- **Google Gemma Terms of Use**: <https://ai.google.dev/gemma/terms>
- **Google Gemma Prohibited Use Policy**: <https://ai.google.dev/gemma/prohibited_use_policy>
- Retention of the accompanying [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) files.

## 3. Training Data Provenance & Zero-Contamination Audit (`big70_v3_clean`)
All M6 public release checkpoints (`Wren-Translate-270M-6L` and `Wren-Translate-330M-12L`) are trained exclusively on **`big70_v3_clean`**:
- **100.00% `commercial_ok`** (`23,096,781 / 23,096,781` rows across 70 languages and 1,364 directions).
- **Zero private/user data** (`0` rows) and **zero non-commercial/research-only data** (`0` rows).
- **Zero test-set contamination**: `0 / 0 (0.0%)` exact normalized overlap against Google `WMT24++` (16 core languages) and `0 / 0 (0.0%)` exact normalized overlap against `FLORES-200 devtest` (205,477 sentences across 204 languages). See `eval_results/audit_big70_v3_clean.json`.

## 4. Code License
Accompanying inference wrapper (`wren_infer.py`), Gradio demo (`app.py`), and evaluation scripts are licensed under **Apache-2.0**.
