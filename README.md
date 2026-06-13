# Bilingual Arabic–English Scene Captioning for Assistive Wearable Vision

**ARTI-560 Computer Vision — Course Project (2025-2026, Term 2)**

A direct fine-tuning approach vs. translation pipelines for Arabic image captioning.

## Team
- Abdulrhman Alshehri (2220006250) — Lead
- Mohammed Kamal (2220004360)
- Faisal Alotaibi (2220002478)
- Saud Rawdhan (2220000306)
- Ahmed Alakhdar (2220006501)

---

## Project Overview

This project investigates whether **fine-tuning BLIP-2 directly on Arabic captions** produces better Arabic scene descriptions than the common **translate-after-caption** pipeline (English BLIP-2 → Helsinki-NLP translation).

We fine-tune `Salesforce/blip2-opt-2.7b` using **LoRA** (rank=16, α=32, dropout=0.05) on `q_proj` and `v_proj` of the OPT-2.7B decoder — 5.24M trainable parameters (0.14% of total) — on the **Flickr8k-Arabic** dataset.

### Key Results (810 test images, 3 references/image)

| Metric | BLIP-2 + Translation | Ours (LoRA Fine-Tuned) |
|---|---|---|
| BLEU-1 | 22.16% | **32.89%** |
| BLEU-2 | 8.39% | **12.21%** |
| BLEU-4 | 4.70% | **7.18%** |
| ROUGE-L | **37.66%** | 30.76% |

Our model outperforms the translation baseline on all BLEU metrics (lexical precision), while the baseline retains an advantage on ROUGE-L (sentence-level recall) — see the paper's Discussion for analysis of this trade-off.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── BLIP2_LoRA_ArabicCaptioning_FINAL.ipynb   # Full pipeline: data prep, training, evaluation
├── paper/
│   ├── ARTI560_Paper_XeLaTeX.tex                 # Final IEEE paper (XeLaTeX, Arabic support)
│   └── final_report.pdf                          # Compiled final report
├── figures/
│   ├── fig1_loss_curve.png
│   ├── fig2_metric_comparison.png
│   ├── fig3_delta.png
│   ├── fig4_length_dist.png
│   ├── fig5_qualitative.png
│   └── fig6_architecture.png
└── docs/
    └── proposal.docx                             # Approved project proposal
```

---

## Dataset

**Flickr8k-Arabic** — 24,273 Arabic captions across 8,091 images (3 captions/image), Modern Standard Arabic, human-annotated.

- Captions source: [`ObeidaElJundi/Arabic-Image-Captioning`](https://github.com/ObeidaElJundi/Arabic-Image-Captioning) (`data/Flickr8k_text/Flickr8k.arabic.full.txt`)
- Images source: [`jbrownlee/Datasets`](https://github.com/jbrownlee/Datasets) Flickr8k release

| Split | Images | Captions |
|---|---|---|
| Train | 6,472 | 19,416 |
| Validation | 809 | 2,427 |
| Test | 810 | 2,430 |
| **Total** | **8,091** | **24,273** |

Split is 80/10/10, stratified at the image level (no image appears in multiple splits).

---

## Reproducing Results

### Requirements

- Google Colab with **A100 or H100 GPU** (training takes ~2.5–3 hours for 5 epochs on H100)
- Google Drive for checkpoint/data persistence
- See [`requirements.txt`](requirements.txt) for Python dependencies

### Steps

1. **Open** `notebooks/BLIP2_LoRA_ArabicCaptioning_FINAL.ipynb` in Google Colab
2. **Mount your Google Drive** and create a folder (default expected path: `/content/drive/MyDrive/Computer Vision/`)
3. Run cells in order:

| Cell | Purpose |
|---|---|
| 1 | Install dependencies |
| 2 | Mount Drive, setup paths, checkpoint helpers |
| 3 | Download & index Flickr8k images (filename-based lookup) |
| 4 | Load dataset splits |
| 5 | Define Dataset class |
| 6 / 6B | Load BLIP-2 + apply LoRA (6) **or** load existing trained weights (6B) |
| 7 | Sanity check |
| 8 | Build DataLoaders |
| 9 | Training loop (resumable via checkpoint) |
| 10 | Single-image inference test |
| 11 | Full evaluation — BLEU/ROUGE + qualitative samples |

4. To reproduce the **baseline** (BLIP-2 + Helsinki-NLP translation), run the baseline evaluation cell included at the end of the notebook — this loads a clean (non-LoRA) BLIP-2 instance and the `Helsinki-NLP/opus-mt-en-ar` translation model.

### Notes on Reproducibility

- The dataset image lookup is **filename-based** (not positional) to avoid image/caption misalignment.
- Arabic text is tokenized with a Unicode-aware regex (`re.findall(r'\b\w+\b', text, re.UNICODE)`) before computing BLEU/ROUGE, since whitespace tokenization underestimates Arabic lexical overlap.
- Best model weights (`best_lora_weights/`) are checkpointed automatically based on validation loss.
- Decoding: beam search, `num_beams=4`, `max_new_tokens=75`.

---

## Training Convergence

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 0.455 | 0.462 |
| 2 | 0.425 | 0.442 |
| 3 | 0.410 | 0.433 |
| 4 | 0.389 | 0.425 |
| 5 | 0.370 | **0.418** |

---

## Citation / References

Key references used in this work (full list in the paper):

- Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, ICML 2023
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- El Jundi et al., *Arabic Image Captioning* (Flickr8k-Arabic dataset)
- Tiedemann & Thottingal, *OPUS-MT — Building Open Translation Services for the World*, EAMT 2020

---

## License

This project is submitted as coursework for ARTI-560 (Computer Vision), Imam Abdulrahman Bin Faisal University, Term 2 2025-2026.
