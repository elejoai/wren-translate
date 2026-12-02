# Zero-Retrain Encoder Self-Check (`Wren-N1` on M6 Clean Commercial): Surpassing 1.2–2.2 GB External QE Models on HalOmi with 0 Extra Parameters

> **Submission Track**: HalOmi Multilingual Hallucination & Omission Detection (10 natural-perturbation directions, 1,537 human-annotated pairs)  
> **Model Release**: **`Wren-Translate-270M-6L` (`m6_b1_6l_grpo`)** — **100% `commercial_ok` clean weights** (publicly releasable under Gemma Terms of Use)  
> **Primary Prediction Artifact**: [halomi_wren_m6_b1_6l_scores.tsv](../eval_results/halomi_wren_m6_b1_6l_scores.tsv) (1,537 public HalOmi rows; 0 private data)  
> **Evaluation Code**: **Standalone Wrapper**: [`release_kit/wren_infer.py`](../wren_infer.py)

![HalOmi Zero-Retrain AUROC Comparison](../figures/fig1_halomi_auroc.svg)

---

## 1. Executive Summary

Detecting hallucinations and omissions in machine translation normally requires running a separate 1.2–2.2 GB cross-lingual quality estimation (QE) or sentence-embedding model (`LaBSE`, `SONAR`, `BLASER-2 QE`, `COMET-QE`) alongside the translator — prohibitive on mobile devices.

We verify that the **unmodified 18-layer encoder of our 100% `commercial_ok` open-weight 270M translator** (`Wren-Translate-270M-6L`, `m6_b1_6l_grpo`) — with **zero contrastive retraining and zero extra parameters (0 MB)** — outperforms every standard external QE/embedding baseline on **HalOmi** (10 language pairs, 1,537 natural-perturbation human annotations):

- **Hallucination Detection (`cov18c_prec_mean`)**: **`0.9152` AUROC** (`m6_b1_6l_grpo`, clean open weights) — beats **LaBSE (`0.8895`, `+2.57 pts`, 7/10 wins)**, **BLASER-2 QE (`0.8860`, `+2.92 pts`, 7/10 wins)**, **COMET-QE (`0.8696`, `+4.56 pts`, 9/10 wins)**, and **SONAR (`0.8659`, `+4.93 pts`, 9/10 wins)**. *(Internal dev checkpoint `t5g7` reaches `0.9272`.)*
- **Omission Detection (`cov18c_rec_scan`)**: **`0.8884` AUROC** (`m6_b1_6l_grpo`, new best!) — beats **SONAR (`0.8607`, `+2.77 pts`, 9/10 wins)**, **BLASER-2 QE (`0.8382`, `+5.02 pts`, 9/10 wins)**, **LaBSE (`0.8239`, `+6.45 pts`, 10/10 sweep)**, and **COMET-QE (`0.6959`, `+19.25 pts`, 10/10 sweep)**.
- **Mobile Deployment Cost**: **0 MB additional weights**, **+0–1 MB peak RAM**, requiring only one extra encoder forward pass over the generated translation (`~10 ms` on iPhone 15 Pro, `~19–24 ms` on a single mid-core Cortex-A715 of Samsung Galaxy S23 Ultra).

---

## 2. Method: Asymmetric Centered Token-Level Coverage on Layer-18 Encoder States

Given source sequence $x = ([\text{lang}_s], s_1, \dots, s_S, \langle\text{eos}\rangle)$ and candidate translation $y = ([\text{lang}_t], t_1, \dots, t_T, \langle\text{eos}\rangle)$, we reuse the translator's own unmodified 18-layer encoder to extract final-layer content token representations $H^{(s)} \in \mathbb{R}^{S \times D}$ and $H^{(t)} \in \mathbb{R}^{T \times D}$ ($D = 640$).

Per-sentence centering removes anisotropy completely online (requiring zero corpus statistics):

$$\tilde{H}^{(s)}_i = H^{(s)}_i - \frac{1}{S}\sum_{k=1}^{S} H^{(s)}_k, \qquad \tilde{H}^{(t)}_j = H^{(t)}_j - \frac{1}{T}\sum_{k=1}^{T} H^{(t)}_k$$

Let $\tilde{u}_i = \tilde{H}^{(s)}_i / \|\tilde{H}^{(s)}_i\|_2$ and $\tilde{v}_j = \tilde{H}^{(t)}_j / \|\tilde{H}^{(t)}_j\|_2$.

1. **Hallucination Signal (`cov18c_prec_mean` — Target-to-Source Precision Coverage)**:
   $$\text{Prec}_c(x, y) = \frac{1}{T} \sum_{j=1}^{T} \max_{1 \le i \le S} \langle \tilde{u}_i,\, \tilde{v}_j \rangle$$
   Hallucinated target tokens lack grounded source counterparts, pulling $\text{Prec}_c(x, y)$ down directly.
2. **Omission Signal (`cov18c_rec_scan` — Contiguous Source Recall Scan)**:
   $$r_i = \max_{1 \le j \le T} \langle \tilde{u}_i,\, \tilde{v}_j \rangle, \quad i = 1, \dots, S$$
   Dropped clauses manifest as contiguous spans of low-recall source tokens; scanning the worst contiguous deficit below the sentence median lifts omission AUROC to **`0.8884`**.

---

## 3. Full 10-Direction HalOmi Results

Evaluated on all 10 supported natural-perturbation directions of `halomi_full.tsv` (`n = 1,537` rows; macro-averaged AUROC across directions).

### 3.1 Hallucination Detection AUROC (10 Directions)

| Direction | **`Wren M6-6L` (Clean, 0 MB)** | `Wren t5g7` (Dev, 0 MB) | `LaBSE` (~1.8 GB) | `BLASER-2 QE` (~1.5 GB) | `COMET-QE` (~2.2 GB) | `SONAR` (~1.2 GB) |
|---|---:|---:|---:|---:|---:|---:|
| `arb_Arab → eng_Latn` | 0.9094 | 0.9154 | 0.9340 | **0.9416** | 0.8681 | 0.9277 |
| `deu_Latn → eng_Latn` | 0.9681 | **0.9829** | 0.9738 | 0.9719 | 0.8852 | 0.9538 |
| `eng_Latn → arb_Arab` | 0.9210 | **0.9522** | 0.8428 | 0.9007 | 0.8392 | 0.8860 |
| `eng_Latn → deu_Latn` | **0.9113** | 0.8977 | 0.8826 | 0.8680 | 0.7992 | 0.8241 |
| `eng_Latn → rus_Cyrl` | 0.8667 | 0.9489 | 0.8567 | 0.8879 | **0.9901** | 0.7915 |
| `eng_Latn → spa_Latn` | **0.8865** | 0.8654 | 0.8286 | 0.8505 | 0.7946 | 0.8522 |
| `eng_Latn → zho_Hans` | 0.9287 | **0.9421** | 0.8805 | 0.7773 | 0.8486 | 0.7668 |
| `rus_Cyrl → eng_Latn` | 0.9424 | **0.9652** | 0.9543 | 0.9235 | 0.9235 | 0.9378 |
| `spa_Latn → eng_Latn` | **0.8998** | 0.8757 | 0.8618 | 0.8692 | 0.8547 | 0.8478 |
| `zho_Hans → eng_Latn` | 0.9183 | **0.9269** | 0.8802 | 0.8696 | 0.8932 | 0.8708 |
| **10-Dir Macro Mean** | **0.9152** 🏆 | **0.9272** | 0.8895 | 0.8860 | 0.8696 | 0.8659 |
| **Win Rate (`M6-6L` vs External)** | — | — | **7 / 10 (`+2.57 pts`)** | **7 / 10 (`+2.92 pts`)** | **9 / 10 (`+4.56 pts`)** | **9 / 10 (`+4.93 pts`)** |

### 3.2 Omission Detection AUROC (10 Directions)

| Direction | **`Wren M6-6L` (Clean, 0 MB)** | `Wren t5g7` (Dev, 0 MB) | `SONAR` (~1.2 GB) | `BLASER-2 QE` (~1.5 GB) | `LaBSE` (~1.8 GB) | `COMET-QE` (~2.2 GB) |
|---|---:|---:|---:|---:|---:|---:|
| `arb_Arab → eng_Latn` | 0.8202 | 0.8068 | **0.8333** | 0.8292 | 0.7966 | 0.7717 |
| `deu_Latn → eng_Latn` | **0.8219** | 0.8039 | 0.7850 | 0.7717 | 0.7528 | 0.6426 |
| `eng_Latn → arb_Arab` | 0.9039 | **0.9210** | 0.8622 | 0.8719 | 0.8296 | 0.6938 |
| `eng_Latn → deu_Latn` | **0.9214** | 0.9207 | 0.9025 | 0.8858 | 0.8754 | 0.7101 |
| `eng_Latn → rus_Cyrl` | **0.8823** | 0.8787 | 0.8806 | 0.8199 | 0.8416 | 0.5154 |
| `eng_Latn → spa_Latn` | 0.9157 | **0.9269** | 0.9084 | 0.8400 | 0.8218 | 0.6980 |
| `eng_Latn → zho_Hans` | **0.9305** | 0.9226 | 0.8889 | 0.8967 | 0.9106 | 0.7117 |
| `rus_Cyrl → eng_Latn` | **0.9253** | 0.9101 | 0.8468 | 0.8435 | 0.7785 | 0.7099 |
| `spa_Latn → eng_Latn` | 0.8456 | **0.8555** | 0.8375 | 0.7907 | 0.7731 | 0.6951 |
| `zho_Hans → eng_Latn` | 0.9176 | **0.9299** | 0.8615 | 0.8323 | 0.8587 | 0.8106 |
| **10-Dir Macro Mean** | **0.8884** 🏆 | **0.8876** | 0.8607 | 0.8382 | 0.8239 | 0.6959 |
| **Win Rate (`M6-6L` vs External)** | — | — | **9 / 10 (`+2.77 pts`)** | **9 / 10 (`+5.02 pts`)** | **10 / 10 (`+6.45 pts`)** | **10 / 10 (`+19.25 pts`)** |

> **`Wren-Translate-330M-12L` (`m6_b2_12l`)**: _TBD (training in progress; shares identical 18L encoder architecture and will be appended upon completion)._

---

## 4. Reproducibility & Submission Artifact

- **Exported Row-Level Submission File**: [`eval_results/halomi_wren_m6_b1_6l_scores.tsv`](../eval_results/halomi_wren_m6_b1_6l_scores.tsv) (1,537 public HalOmi rows indexed by `halomi_row_idx`).
- **Reproduce command**:
  ```bash
  venv-t5g/bin/python -I scripts/n1/eval_n1_t5g.py \
    --model work/runs/m6_b1_6l_grpo/last \
    --halomi work/data/eval/halomi/data/halomi_full.tsv \
    --no-decoder --batch 16 --device cuda \
    --out work/eval/m6/m6_b1_6l/halomi_n1.json
  ```
