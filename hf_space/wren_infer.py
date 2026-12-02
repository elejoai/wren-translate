#!/usr/bin/env python3
"""Standalone inference & zero-retrain N1 self-check wrapper for Wren-Translate (T5Gemma 2).

Zero internal repository dependencies — works directly with Hugging Face Hub checkpoints
(e.g. `your-org/Wren-Translate-270M-6L`) using standard `transformers` + `torch`.

Example:
    from wren_infer import WrenTranslator
    tr = WrenTranslator("ELEJOAI/Wren-Translate-270M-6L")
    res = tr.translate("Artificial intelligence is reshaping mobile computing.", "en", "zh", verify=True)
    print(res)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Frozen 70-language Phase-1 table (matches training tag assignment <unused100>..<unused170>)
LANG_NAMES: Dict[str, str] = {
    "zh": "Chinese (Simplified) / 中文",
    "en": "English / 英语",
    "yue": "Cantonese / 粤语",
    "ja": "Japanese / 日语",
    "ko": "Korean / 韩语",
    "es": "Spanish / 西班牙语",
    "fr": "French / 法语",
    "de": "German / 德语",
    "it": "Italian / 意大利语",
    "pt": "Portuguese / 葡萄牙语",
    "ru": "Russian / 俄语",
    "ar": "Arabic / 阿拉伯语",
    "tr": "Turkish / 土耳其语",
    "nl": "Dutch / 荷兰语",
    "pl": "Polish / 波兰语",
    "vi": "Vietnamese / 越南语",
    "th": "Thai / 泰语",
    "id": "Indonesian / 印尼语",
    "ms": "Malay / 马来语",
    "tl": "Tagalog / 他加禄语",
    "hi": "Hindi / 印地语",
    "bn": "Bengali / 孟加拉语",
    "ur": "Urdu / 乌尔都语",
    "fa": "Persian / 波斯语",
    "uk": "Ukrainian / 乌克兰语",
    "cs": "Czech / 捷克语",
    "sk": "Slovak / 斯洛伐克语",
    "sv": "Swedish / 瑞典语",
    "da": "Danish / 丹麦语",
    "nb": "Norwegian Bokmål / 挪威语",
    "fi": "Finnish / 芬兰语",
    "el": "Greek / 希腊语",
    "hu": "Hungarian / 匈牙利语",
    "ro": "Romanian / 罗马尼亚语",
    "bg": "Bulgarian / 保加利亚语",
    "hr": "Croatian / 克罗地亚语",
    "sr": "Serbian / 塞尔维亚语",
    "sl": "Slovenian / 斯洛文尼亚语",
    "et": "Estonian / 爱沙尼亚语",
    "lv": "Latvian / 拉脱维亚语",
    "lt": "Lithuanian / 立陶宛语",
    "he": "Hebrew / 希伯来语",
    "kk": "Kazakh (Cyrillic) / 哈萨克语",
    "uz": "Uzbek (Latin) / 乌兹别克语",
    "az": "Azerbaijani / 阿塞拜疆语",
    "sw": "Swahili / 斯瓦希里语",
    "sq": "Albanian / 阿尔巴尼亚语",
    "ne": "Nepali / 尼泊尔语",
    "pa": "Punjabi / 旁遮普语",
    "mr": "Marathi / 马拉地语",
    "gu": "Gujarati / 古吉拉特语",
    "ta": "Tamil / 泰米尔语",
    "te": "Telugu / 泰卢固语",
    "mn": "Mongolian (Cyrillic) / 蒙古语",
    "km": "Khmer / 高棉语",
    "my": "Burmese / 缅甸语",
    "lo": "Lao / 老挝语",
    "mt": "Maltese / 马耳他语",
    "ug": "Uyghur / 维吾尔语",
    "ca": "Catalan / 加泰罗尼亚语",
    "eu": "Basque / 巴斯克语",
    "gl": "Galician / 加利西亚语",
    "bs": "Bosnian / 波斯尼亚语",
    "mk": "Macedonian / 马其顿语",
    "be": "Belarusian / 白俄罗斯语",
    "cy": "Welsh / 威尔士语",
    "af": "Afrikaans / 南非荷兰语",
    "ka": "Georgian / 格鲁吉亚语",
    "ceb": "Cebuano / 宿务语",
    "is": "Icelandic / 冰岛语",
}

# Frozen tag order used during training (do NOT re-sort; includes reserved slot for bo)
_BASE69 = sorted(list(LANG_NAMES.keys() - {"ceb", "is"}) + ["bo"])
GEMMA_ORDER: Tuple[str, ...] = tuple(_BASE69) + ("ceb", "is")
GEMMA_TAG_OFFSET = 100

QUOTE_LANGS = {"zh", "yue", "ja", "ko"}
_APOS = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201a": "'", "\u2013": "-"})
_QUOT = str.maketrans({"\u201c": '"', "\u201d": '"', "\u201e": '"'})
_FULL = {",": "\uff0c", ";": "\uff1b", ":": "\uff1a", "?": "\uff1f", "!": "\uff01", "(": "\uff08", ")": "\uff09"}


def norm_text(text: str, lang: str) -> str:
    text = text.translate(_APOS)
    return text if lang in QUOTE_LANGS else text.translate(_QUOT)


def _is_cjk(c: str) -> bool:
    return "\u2e80" <= c <= "\u9fff" or "\uff00" <= c <= "\uffef" or "\u3000" <= c <= "\u303f"


def postprocess(text: str, lang: str) -> str:
    if text.startswith("<unused"):
        text = text[text.find(">") + 1:].lstrip()
    for q in "\u00ab\u201c\u300a":
        text = text.replace(q + " ", q)
    for q in "\u00bb\u201d\u300b":
        text = text.replace(" " + q, q)
    if lang not in ("zh", "yue", "ja"):
        return text
    out = []
    for i, c in enumerate(text):
        prev = out[-1] if out else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c == " " and ((prev and _is_cjk(prev)) or (nxt and _is_cjk(nxt))):
            continue
        if c in _FULL and ((prev and _is_cjk(prev)) or (nxt and _is_cjk(nxt))):
            c = _FULL[c]
        out.append(c)
    return "".join(out)


def _scan_min_span(vals: torch.Tensor) -> float:
    """Contiguous deficit scan statistic over per-source-token recall coverage (Wren-N1 omission)."""
    n = int(vals.numel())
    if n == 0:
        return 0.0
    if n == 1:
        return float(vals[0].item())
    med = float(vals.median().item())
    # Max contiguous deficit below median, normalized by sqrt(length)
    arr = (med - vals).tolist()
    best = 0.0
    for i in range(n):
        s = 0.0
        for j in range(i, n):
            s += arr[j]
            if s > 0:
                score = s / math.sqrt(j - i + 1)
                if score > best:
                    best = score
    return -best


class WrenTranslator:
    """70-language T5Gemma 2 translator with built-in zero-extra-weight N1 self-check."""

    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if dtype == torch.bfloat16:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=torch.bfloat16)
        else:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(dtype=dtype)
        # Drop unused SigLIP vision_tower (~417M params) to keep RAM minimal for text translation
        enc = self.model.get_encoder()
        for attr in ("vision_tower", "multi_modal_projector"):
            if getattr(enc, attr, None) is not None:
                setattr(enc, attr, None)
        self.model = self.model.to(self.device).eval()
        self.lang_id = {
            lang: self.tok.convert_tokens_to_ids(f"<unused{GEMMA_TAG_OFFSET + idx}>")
            for idx, lang in enumerate(GEMMA_ORDER)
        }
        self.start_id = (
            getattr(self.model.config, "decoder_start_token_id", None)
            or getattr(self.model.generation_config, "decoder_start_token_id", None)
            or getattr(self.model.generation_config, "bos_token_id", None)
            or getattr(self.model.config.decoder, "bos_token_id", 2)
        )
        self.eos_id = self.tok.eos_token_id

    def _encode_one(self, text: str, lang: str, max_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        body = self.tok.encode(norm_text(text.strip(), lang), add_special_tokens=False)[: max_len - 2]
        ids = [self.lang_id[lang]] + body + [self.eos_id]
        t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        t_mask = torch.ones_like(t_ids)
        return t_ids, t_mask

    @torch.no_grad()
    def score_n1(self, src: str, mt: str, src_lang: str, tgt_lang: str) -> Dict[str, float]:
        """Zero-retrain N1 hallucination & omission self-check reusing the unmodified encoder."""
        s_ids, s_mask = self._encode_one(src, src_lang)
        t_ids, t_mask = self._encode_one(mt, tgt_lang)
        enc = self.model.get_encoder()
        se = enc(input_ids=s_ids, attention_mask=s_mask, output_hidden_states=True)
        te = enc(input_ids=t_ids, attention_mask=t_mask, output_hidden_states=True)

        sh = se.last_hidden_state[0, 1:-1].float()
        th = te.last_hidden_state[0, 1:-1].float()
        if sh.shape[0] == 0 or th.shape[0] == 0:
            return {"hall_prec": 0.0, "omit_scan": -9.9, "sent_cos": 0.0}

        sent_cos = float(F.cosine_similarity(sh.mean(0, keepdim=True), th.mean(0, keepdim=True)).item())
        sc = sh - sh.mean(0, keepdim=True) if sh.shape[0] > 1 else sh
        tc = th - th.mean(0, keepdim=True) if th.shape[0] > 1 else th
        sim_c = F.normalize(sc, dim=-1) @ F.normalize(tc, dim=-1).T
        hall_prec = float(sim_c.max(dim=0).values.mean().item())
        rec_per_src = sim_c.max(dim=1).values
        omit_scan = _scan_min_span(rec_per_src)
        return {
            "hall_prec": round(hall_prec, 4),
            "omit_scan": round(omit_scan, 4),
            "sent_cos": round(sent_cos, 4),
        }

    @torch.no_grad()
    def translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        num_beams: int = 4,
        max_len: int = 256,
        verify: bool = False,
    ) -> Dict[str, object]:
        if src_lang not in LANG_NAMES or tgt_lang not in LANG_NAMES:
            raise ValueError(f"Unsupported language pair: {src_lang} -> {tgt_lang}")
        ids, mask = self._encode_one(text, src_lang, max_len=max_len)
        dec = torch.tensor([[self.start_id, self.lang_id[tgt_lang]]], dtype=torch.long, device=self.device)
        mx = min(int(ids.shape[1] * 2.2) + 24, max_len)
        gen = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            decoder_input_ids=dec,
            num_beams=num_beams,
            do_sample=False,
            max_new_tokens=mx,
            eos_token_id=self.eos_id,
            pad_token_id=self.tok.pad_token_id,
        )
        row = gen[0, 2:].tolist()
        if self.eos_id in row:
            row = row[: row.index(self.eos_id)]
        hyp = postprocess(self.tok.decode(row, skip_special_tokens=True).strip(), tgt_lang)
        res: Dict[str, object] = {"translation": hyp}
        if verify:
            res["n1_self_check"] = self.score_n1(text, hyp, src_lang, tgt_lang)
        return res
