# Beyond the Marchenko–Pastur Edge: Context-Gated Spectral Floor Modulation

Code, experiments, and diagnostic probes for **"Beyond the Marchenko–Pastur Edge: Context-Gated Spectral Floor Modulation for Factual Recall in Transformers"** (Neha Mishra, December 2026).

## Overview
We apply Random Matrix Theory (RMT) to every weight matrix of GPT-2 Small (124M) and GPT-2 Medium (355M) and show that 93–96% of singular directions lie below the Marchenko–Pastur (MP) noise edge while carrying 77.2–79.8% of total Frobenius energy. Projecting the sub-MP spectral floor of late MLP layers onto the vocabulary reveals that it acts as a generic function-word prior that competes with entity predictions.

We introduce a **Context-Gated Spectral Floor Modulator**—a linear gate of 769 parameters (GPT-2 Small) or 1,025 parameters (GPT-2 Medium)—that scales the spectral floor per token from the hidden state. Across 12/12 cross-validated runs on held-out CounterFact prompts, the gate dominates every fixed rank truncation on the recall–perplexity Pareto frontier while lowering WikiText-2 perplexity below the unmodified baseline (`38.57 → 37.67` on Small; `27.74 → 27.24` on Medium).

## Repository Contents
* `gpt2_svd_spectra.ipynb` — Full Colab notebook with saved outputs covering all experiments, controls, and publication figures.

### Notebook Roadmap
| Notebook Section | Description | Paper Reference |
| :--- | :--- | :--- |
| **Part 1 & Part 2** | Marchenko–Pastur spectral profiling, global rank truncation, and single-matrix sensitivity maps | Table 1, Figure 1(a–b) |
| **Part 3B & Part 4A** | Activation-weighted SVD (ASVD), random-subspace controls (5 seeds), and dynamic MP-edge pruning | Section 4.3, Figure 1(c), Figure 2(b) |
| **Part 4B–4D** | Cross-layer wave overlap, shared-basis SVD (all layers vs. middle layers 2–8), and unified pipeline | Section 4.3 |
| **Part 5** | Vocabulary logit-shift diagnosis of Layer 11 `mlp_in` spectral floor | Table 2, Figure 2(a) |
| **Part 6 & Part 7** | Training and 2-fold cross-validation of the Context-Gated Spectral Floor Modulator (GPT-2 Small & Medium) | Table 3, Figure 3 |
| **Diagnostic Probes (A–E)** | Format-confound, position, short non-factual prompts, distracting context, and in-text entity checks | Table 4, Section 5 |

*Note: The notebook also contains a few additional exploratory checks (e.g., parameter/energy accounting in Part 3A and wave-alignment plots in Part 4B) kept for transparency.*

## Reproduction
1. Open `gpt2_svd_spectra.ipynb` in Google Colab (recommended runtime: **T4 GPU**).
2. Datasets (`Salesforce/wikitext` `wikitext-2-raw-v1` and `NeelNanda/counterfact-tracing`) and models (`gpt2`, `gpt2-medium`) are downloaded automatically via Hugging Face `transformers` and `datasets`.
3. Fixed random seed `42` is used to sample the 100 single-token CounterFact prompts and create the two disjoint 50-prompt cross-validation folds (A and B).

## Requirements
```text
torch
transformers
datasets
numpy
pandas
matplotlib
scikit-learn

```
## Contact
Neha Mishra — `neham258@gmail.com`

## Acknowledgements
Experiments were run in Google Colab. Gemini was used to assist with coding and debugging.
