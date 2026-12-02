---
title: Wren-Translate-270M (70 Languages + N1 Self-Check)
emoji: 🐦
colorFrom: blue
colorTo: teal
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: other
short_description: 70-language 270M on-device MT + 0-MB HalOmi hallucination/omission self-check
---

# Wren-Translate-270M Interactive Demo

Live interactive demo for **Wren-Translate-270M** (M6 Clean Commercial, 100% `commercial_ok`), featuring:
1. **70-language translation** (including Uyghur, Cantonese, Icelandic, Cebuano, and major Asian/European/Middle-Eastern languages).
2. **Real-time `Wren-N1` Hallucination & Omission Self-Check** using the translator's own unmodified encoder (`0 MB` extra weights).

## Deployment Instructions
1. `wren_infer.py` is bundled alongside `app.py` and `requirements.txt`.
2. Default model repo: `WREN_MODEL_ID = ELEJOAI/Wren-Translate-270M-6L`.
   - While the model repo is Private, add a Space Secret named `HF_TOKEN` with read access (or switch both the model repo and Space to Public to run with zero token).
3. Works out of the box on Hugging Face **CPU Basic (free)** or **ZeroGPU**.
4. **GitHub & Benchmarks**: <https://github.com/elejoai/wren-translate> | **Commercial Licensing**: **ELEJOAI** (`x@elejoai.com`).
