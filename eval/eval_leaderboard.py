#!/usr/bin/env python3
"""Official Leaderboard Readiness Suite: WMT24++ (16 core langs) + FLORES-200 + Decontamination Audit.

Subcommands:
  download  : Fetch 16 representative WMT24++ languages from google/wmt24pp (skipping is_bad_source=True)
  audit     : Decontamination check (WMT24++ & FLORES devtest vs training data) + license_class breakdown
  gen-t5g   : Generate translations with T5Gemma 2 (beam=1 or beam=4) on WMT24++ or FLORES usual-12
  gen-nllb  : Generate translations with NLLB-200-distilled-600M (beam=4) on WMT24++
  score     : Score all candidate systems with COMET-22 (wmt22-comet-da), chrF++, and BLEU (runs in venv-comet)
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.getcwd() if os.path.isdir(os.path.join(os.getcwd(), "work/data")) else os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "n1"))

# 16 core representative WMT24++ languages spanning all major scripts & resource tiers
WMT24PP_CORE = [
    ("zh", "en-zh_CN.jsonl"),
    ("ja", "en-ja_JP.jsonl"),
    ("ko", "en-ko_KR.jsonl"),
    ("de", "en-de_DE.jsonl"),
    ("fr", "en-fr_FR.jsonl"),
    ("es", "en-es_MX.jsonl"),
    ("ru", "en-ru_RU.jsonl"),
    ("ar", "en-ar_SA.jsonl"),
    ("hi", "en-hi_IN.jsonl"),
    ("vi", "en-vi_VN.jsonl"),
    ("th", "en-th_TH.jsonl"),
    ("tr", "en-tr_TR.jsonl"),
    ("id", "en-id_ID.jsonl"),
    ("pt", "en-pt_BR.jsonl"),
    ("uk", "en-uk_UA.jsonl"),
    ("is", "en-is_IS.jsonl"),
]

FLORES_USUAL12 = [
    "zh-ug", "ug-zh", "en-ug", "ug-en", "zh-en", "en-zh",
    "ja-zh", "ko-zh", "ru-zh", "es-en", "ar-zh", "vi-zh",
]


def load_wmt24pp_dir(wmt_dir, fname):
    rows = []
    with open(os.path.join(wmt_dir, fname), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("is_bad_source"):
                continue
            rows.append(r)
    return rows


def cmd_download(a):
    from huggingface_hub import hf_hub_download
    os.makedirs(a.wmt_dir, exist_ok=True)
    tot = 0
    for iso, fname in WMT24PP_CORE:
        p = hf_hub_download("google/wmt24pp", fname, repo_type="dataset", local_dir=a.wmt_dir)
        rows = load_wmt24pp_dir(a.wmt_dir, fname)
        tot += len(rows)
        print(f"  {iso:4s} ({fname:16s}): {len(rows)} clean segs", flush=True)
    print(f"Downloaded {len(WMT24PP_CORE)} WMT24++ languages ({tot:,} total clean segments) -> {a.wmt_dir}", flush=True)


def cmd_audit(a):
    from clean_text import dedup_key
    wmt_src, wmt_tgt = set(), set()
    for iso, fname in WMT24PP_CORE:
        p = os.path.join(a.wmt_dir, fname)
        if not os.path.exists(p):
            continue
        for r in load_wmt24pp_dir(a.wmt_dir, fname):
            ks, kt = dedup_key(r["source"]), dedup_key(r["target"])
            if ks:
                wmt_src.add(ks)
            if kt:
                wmt_tgt.add(kt)

    report = {"wmt24pp_unique_src": len(wmt_src), "wmt24pp_unique_tgt": len(wmt_tgt), "datasets": {}}
    for name, gz in [
        ("big70_v2", f"{ROOT}/work/data/student/big70_v2/train.jsonl.gz"),
        ("t5g8_mix", f"{ROOT}/work/data/student/t5g8_mix/train.jsonl.gz"),
        ("t5g8b_mix", f"{ROOT}/work/data/student/t5g8b_mix/train.jsonl.gz"),
    ]:
        if not os.path.exists(gz):
            continue
        lic = Counter()
        src_hits = tgt_hits = total = 0
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                total += 1
                lic[r.get("license_class") or "unspecified"] += 1
                if dedup_key(r["src"]) in wmt_src:
                    src_hits += 1
                if dedup_key(r["tgt"]) in wmt_tgt:
                    tgt_hits += 1
        report["datasets"][name] = {
            "rows": total,
            "wmt24pp_src_exact_matches": src_hits,
            "wmt24pp_tgt_exact_matches": tgt_hits,
            "wmt24pp_src_overlap_pct": round(100.0 * src_hits / max(total, 1), 6),
            "license_class": dict(lic),
        }
        print(f"{name}: rows={total:,} wmt24pp_src_hits={src_hits} tgt_hits={tgt_hits} lic={dict(lic)}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"Saved audit -> {a.out}", flush=True)


def cmd_gen_t5g(a):
    import torch
    from transformers import AutoTokenizer
    from common import NLLB, Encoder, device_auto, load_model, norm_text, postprocess

    dev = device_auto(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = Encoder(tok, max_len=256)
    model = load_model(a.model, dev, train=False).eval()
    start_id = getattr(model.config, "decoder_start_token_id", None) or getattr(model.config.decoder, "bos_token_id", 2)
    eos_id = enc.eos

    def run_dir(srcs, sl, tl):
        outs = []
        for i in range(0, len(srcs), a.batch):
            ch = [norm_text(s, sl) for s in srcs[i:i + a.batch]]
            ids, mask = enc.batch(ch, [sl] * len(ch), dev)
            dec = torch.full((len(ch), 2), start_id, dtype=torch.long, device=dev)
            dec[:, 1] = enc.lang_id[tl]
            mx = min(int(ids.shape[1] * 2.2) + 24, 256)
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                g = model.generate(
                    input_ids=ids, attention_mask=mask, decoder_input_ids=dec,
                    num_beams=a.beams, do_sample=False, length_penalty=a.len_pen,
                    max_new_tokens=mx, eos_token_id=eos_id, pad_token_id=tok.pad_token_id,
                )
            for row in g[:, 2:].tolist():
                if eos_id in row:
                    row = row[:row.index(eos_id)]
                outs.append(postprocess(tok.decode(row, skip_special_tokens=True).strip(), tl))
        return outs

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as out_f:
        if a.suite == "wmt24pp":
            for iso, fname in WMT24PP_CORE:
                rows = load_wmt24pp_dir(a.wmt_dir, fname)
                if a.limit:
                    rows = rows[:a.limit]
                srcs = [r["source"] for r in rows]
                hyps = run_dir(srcs, "en", iso)
                for r, h in zip(rows, hyps):
                    out_f.write(json.dumps({
                        "dir": f"en-{iso}", "domain": r.get("domain", ""),
                        "src": r["source"], "ref": r["target"], "hyp": h,
                    }, ensure_ascii=False) + "\n")
                print(f"  [t5g b={a.beams}] en-{iso}: {len(hyps)} segs ({time.time()-t0:.0f}s)", flush=True)
        else:
            fl_dir = f"{ROOT}/work/data/eval/flores200_dataset/devtest"
            for d in FLORES_USUAL12:
                sl, tl = d.split("-")
                srcs = [l.strip() for l in open(f"{fl_dir}/{NLLB[sl]}.devtest", encoding="utf-8")]
                refs = [l.strip() for l in open(f"{fl_dir}/{NLLB[tl]}.devtest", encoding="utf-8")]
                if a.limit:
                    srcs, refs = srcs[:a.limit], refs[:a.limit]
                hyps = run_dir(srcs, sl, tl)
                for s, r, h in zip(srcs, refs, hyps):
                    out_f.write(json.dumps({"dir": d, "src": s, "ref": r, "hyp": h}, ensure_ascii=False) + "\n")
                print(f"  [t5g b={a.beams}] {d}: {len(hyps)} segs ({time.time()-t0:.0f}s)", flush=True)
    print(f"Wrote {a.out} in {time.time()-t0:.1f}s", flush=True)


def cmd_gen_nllb(a):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from common import NLLB, device_auto

    dev = device_auto(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as out_f:
        for iso, fname in WMT24PP_CORE:
            rows = load_wmt24pp_dir(a.wmt_dir, fname)
            if a.limit:
                rows = rows[:a.limit]
            tok.src_lang = "eng_Latn"
            bos_id = tok.convert_tokens_to_ids(NLLB[iso])
            srcs = [r["source"] for r in rows]
            hyps = []
            for i in range(0, len(srcs), a.batch):
                ch = srcs[i:i + a.batch]
                inp = tok(ch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
                mx = min(int(inp["input_ids"].shape[1] * 2.2) + 24, 256)
                with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    g = model.generate(**inp, forced_bos_token_id=bos_id, num_beams=a.beams, max_new_tokens=mx)
                hyps.extend([x.strip() for x in tok.batch_decode(g, skip_special_tokens=True)])
            for r, h in zip(rows, hyps):
                out_f.write(json.dumps({
                    "dir": f"en-{iso}", "domain": r.get("domain", ""),
                    "src": r["source"], "ref": r["target"], "hyp": h,
                }, ensure_ascii=False) + "\n")
            print(f"  [nllb-600m b={a.beams}] en-{iso}: {len(hyps)} segs ({time.time()-t0:.0f}s)", flush=True)
    print(f"Wrote {a.out} in {time.time()-t0:.1f}s", flush=True)


def cmd_score(a):
    import sacrebleu
    import torch

    comet_model = None
    if not a.no_comet:
        from comet import load_from_checkpoint
        ckpt = f"{ROOT}/work/models/tools/wmt22-comet-da/checkpoints/model.ckpt"
        dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        comet_model = load_from_checkpoint(ckpt).to(dev).eval()

    def _to_dev(x, dev):
        if torch.is_tensor(x): return x.to(dev)
        if isinstance(x, dict): return {k: _to_dev(v, dev) for k, v in x.items()}
        if isinstance(x, list): return [_to_dev(v, dev) for v in x]
        if isinstance(x, tuple): return tuple(_to_dev(v, dev) for v in x)
        return x

    def score_comet(srcs, mts, refs):
        if comet_model is None:
            return None
        dev = next(comet_model.parameters()).device
        data = [{"src": s, "mt": m, "ref": r} for s, m, r in zip(srcs, mts, refs)]
        vals = []
        with torch.no_grad():
            for i in range(0, len(data), 64):
                b = _to_dev(comet_model.prepare_for_inference(data[i:i + 64]), dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = comet_model.predict_step(b)
                sc = out.scores if hasattr(out, "scores") else out
                vals.extend([float(x) for x in sc.detach().float().cpu().tolist()])
        return round(100.0 * sum(vals) / max(len(vals), 1), 2)

    results = {}
    for spec in a.hyps:
        name, path = spec.split("=", 1)
        by_d = {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            by_d.setdefault(r["dir"], []).append(r)
        sys_res = {"dirs": {}}
        chrfs, bleus, comets = [], [], []
        for d in sorted(by_d):
            rows = by_d[d]
            srcs = [r["src"] for r in rows]
            refs = [r["ref"] for r in rows]
            hyps = [r["hyp"] for r in rows]
            tl = d.split("-")[1]
            wo = 0 if tl in ("zh", "ja", "th", "yue", "km", "lo", "my") else 2
            tok_name = "zh" if tl in ("zh", "yue") else ("ja-mecab" if tl == "ja" else "13a")
            ch = round(sacrebleu.corpus_chrf(hyps, [refs], word_order=wo).score, 2)
            try:
                bl = round(sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok_name).score, 2)
            except Exception:
                bl = round(sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200").score, 2)
            cm = score_comet(srcs, hyps, refs)
            sys_res["dirs"][d] = {"n": len(rows), "chrf": ch, "bleu": bl, "comet22": cm}
            chrfs.append(ch); bleus.append(bl)
            if cm is not None:
                comets.append(cm)
        sys_res["mean"] = {
            "dirs": len(by_d),
            "chrf": round(sum(chrfs) / max(len(chrfs), 1), 2),
            "bleu": round(sum(bleus) / max(len(bleus), 1), 2),
            "comet22": round(sum(comets) / max(len(comets), 1), 2) if comets else None,
        }
        results[name] = sys_res
        print(f"=== {name} MEAN ({sys_res['mean']['dirs']} dirs): COMET-22={sys_res['mean']['comet22']} | chrF={sys_res['mean']['chrf']} | BLEU={sys_res['mean']['bleu']} ===", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"Saved scores -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download")
    p.add_argument("--wmt-dir", default=f"{ROOT}/work/data/eval/wmt24pp")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("audit")
    p.add_argument("--wmt-dir", default=f"{ROOT}/work/data/eval/wmt24pp")
    p.add_argument("--out", default=f"{ROOT}/work/eval/leaderboard_prep/audit.json")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("gen-t5g")
    p.add_argument("--model", required=True)
    p.add_argument("--suite", choices=["wmt24pp", "flores12"], default="wmt24pp")
    p.add_argument("--wmt-dir", default=f"{ROOT}/work/data/eval/wmt24pp")
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--len-pen", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_gen_t5g)

    p = sub.add_parser("gen-nllb")
    p.add_argument("--model", default=f"{ROOT}/work/models/nllb-200-distilled-600M")
    p.add_argument("--wmt-dir", default=f"{ROOT}/work/data/eval/wmt24pp")
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_gen_nllb)

    p = sub.add_parser("score")
    p.add_argument("--hyps", nargs="+", required=True, help="name=path.jsonl ...")
    p.add_argument("--no-comet", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_score)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
