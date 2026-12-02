#!/usr/bin/env python3
"""Hugging Face Space Gradio App for Wren-Translate-270M (70 Languages + Real-Time N1 Self-Check).

Deploy directly to Hugging Face Spaces (runs smoothly on free CPU Basic or ZeroGPU).
Set environment variable `WREN_MODEL_ID` to your published Hugging Face model repo ID.
"""
import os
import time
import gradio as gr
from wren_infer import LANG_NAMES, WrenTranslator

MODEL_ID = os.environ.get("WREN_MODEL_ID", "ELEJOAI/Wren-Translate-270M-6L")

_TRANSLATOR = None


def get_translator() -> WrenTranslator:
    global _TRANSLATOR
    if _TRANSLATOR is None:
        _TRANSLATOR = WrenTranslator(MODEL_ID)
    return _TRANSLATOR


CHOICES = [(f"{code} — {name}", code) for code, name in sorted(LANG_NAMES.items())]


def format_n1_badge(n1: dict) -> str:
    hall = n1["hall_prec"]
    omit = n1["omit_scan"]
    cos = n1["sent_cos"]
    hall_status = "🟢 Grounded (Low Hallucination Risk)" if hall >= 0.52 else ("🟡 Borderline" if hall >= 0.38 else "🔴 Potential Hallucination")
    omit_status = "🟢 Complete (Low Omission Risk)" if omit >= -0.65 else ("🟡 Partial Span Risk" if omit >= -1.05 else "🔴 Potential Omission")
    return (
        f"**Hallucination Grounding (`cov18c_prec_mean`)**: `{hall:.4f}` — {hall_status}\n\n"
        f"**Omission Coverage (`cov18c_rec_scan`)**: `{omit:.4f}` — {omit_status}\n\n"
        f"**Sentence Alignment Cosine (`n1_cos`)**: `{cos:.4f}`"
    )


def run_translate(text: str, src_lang: str, tgt_lang: str, beams: int, enable_n1: bool):
    if not text or not text.strip():
        return "", "Enter text to translate.", ""
    if src_lang == tgt_lang:
        return text, "Source and target languages are identical.", ""
    tr = get_translator()
    t0 = time.perf_counter()
    res = tr.translate(text.strip(), src_lang, tgt_lang, num_beams=int(beams), verify=enable_n1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    n1_md = format_n1_badge(res["n1_self_check"]) if enable_n1 else "_N1 Self-Check disabled._"
    meta = f"Model: `{MODEL_ID}` | Direction: `{src_lang} → {tgt_lang}` | Beam: `{beams}` | Latency: `{dt_ms:.1f} ms`"
    return res["translation"], n1_md, meta


with gr.Blocks(title="Wren-Translate-270M: 70-Language On-Device MT + Zero-Weight N1 Self-Check", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🐦 Wren-Translate-270M (ELEJOAI)
        **70-language on-device machine translation (186.9 MB mobile INT8 pack, 30 ms iPhone / 65 ms Android) with built-in zero-extra-weight Hallucination & Omission Self-Check (`Wren-N1`).**

        - **WMT24++ (16 langs)**: `76.40` COMET-22 (beats 2.2× `NLLB-600M` on 12/16 languages, beats 12× `NLLB-3.3B` on 7/16)
        - **FLORES-200 Usual-12**: `84.70` COMET-22 (ties 6.7× `Hy-MT2-1.8B`, beats `NLLB-600M` by `+3.94`)
        - **HalOmi Self-Check (0 MB extra weights)**: `0.9152` Hallucination AUROC / `0.8884` Omission AUROC
        - **GitHub & Benchmarks**: [elejoai/wren-translate](https://github.com/elejoai/wren-translate) | **Commercial Licensing**: `x@elejoai.com` (Research/Evaluation Free; Commercial License Required)
        """
    )
    with gr.Row():
        src_lang = gr.Dropdown(choices=CHOICES, value="en", label="Source Language")
        tgt_lang = gr.Dropdown(choices=CHOICES, value="zh", label="Target Language")
        beams = gr.Slider(minimum=1, maximum=4, step=1, value=4, label="Beam Size (1 = Mobile Fast, 4 = Best Quality)")
        enable_n1 = gr.Checkbox(value=True, label="Enable Zero-Weight N1 Self-Check")

    with gr.Row():
        src_box = gr.Textbox(lines=5, label="Source Text", placeholder="Type or paste text in any of the 70 supported languages...")
        out_box = gr.Textbox(lines=5, label="Translation")

    btn = gr.Button("Translate & Verify", variant="primary")
    n1_out = gr.Markdown(label="Wren-N1 Self-Check")
    meta_out = gr.Markdown()

    gr.Examples(
        examples=[
            ["On-device neural machine translation allows travelers to communicate offline with zero cloud latency.", "en", "zh", 4, True],
            ["今天下午两点我们在会议室讨论端侧翻译模型的量化方案，请提前准备好测试数据。", "zh", "en", 4, True],
            ["The rapid expansion of renewable energy grids requires reliable battery storage across regions.", "en", "de", 4, True],
            ["بۈگۈن ھاۋا ناھايىتى ياخشى، بىز باغچىغا بېرىپ سەيلە قىلايلى.", "ug", "zh", 4, True],
            ["新しいスマートフォン向けオフライン翻訳エンジンは、わずか30ミリ秒で70言語を翻訳できます。", "ja", "zh", 4, True],
        ],
        inputs=[src_box, src_lang, tgt_lang, beams, enable_n1],
    )

    btn.click(fn=run_translate, inputs=[src_box, src_lang, tgt_lang, beams, enable_n1], outputs=[out_box, n1_out, meta_out])

if __name__ == "__main__":
    demo.launch()
