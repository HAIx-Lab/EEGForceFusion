# EEGForceFusion: Joint Tokenised–Continuous Representation Learning for Subject-Independent Grasp Force Decoding

**Paper:** *EEGForceFusion: Joint Tokenised–Continuous Representation Learning for Subject-Independent Grasp Force Decoding*  
**Venue:** IEEE International Conference on Systems, Man, and Cybernetics (SMC) 2026  
**Authors:** Sankalp Sunil Turankar, Yogesh Kumar Meena  
**Affiliation:** Human-AI Interaction (HAIx) Lab, IIT Gandhinagar, India

---

## Overview

EEGForceFusion is a hybrid EEG decoding framework that jointly models continuous and tokenised representations for subject-independent grasp force prediction. Continuous CNN-GRU embeddings capture fine-grained neural structure, while discrete FSQ token sequences are processed by a transformer pre-trained once and then frozen, providing a compact, reusable temporal backbone for real-time streaming inference. An ablation study shows that fusing the two representations **preserves** encoder-level decoding accuracy rather than improving it — the practical value of tokenisation is the frozen, real-time-ready streaming representation it enables, not an accuracy gain.

**Key results on WAY-EEG-GAL (strict LOSO, 12 subjects):**

| Setting | R² | Baseline (EEGForceMap + NNR) |
|---|---|---|
| Offline LOSO | **0.817** | 0.785 |
| Simulated Real-Time LOSO | **0.793 ± 0.054** | 0.785 |
| Inference latency | **~1.6–2.0 ms/sample** | — |

10 of 12 subjects individually exceeded the NNR baseline (binomial sign test, *p* = 0.019).

---

## Architecture

![EEGForceFusion Pipeline](assets/pipeline.png)

*Raw EEG signals are preprocessed and encoded by a CNN-GRU encoder into continuous embeddings (e). These are quantised by an FSQ tokeniser and organised into sequences for causal transformer-based temporal modelling. Local temporal variations (Δe) are computed in parallel. The final prediction fuses e, Δe, and transformer features (h_Tr) through a regression MLP.*

The transformer is deliberately trained in a **shallow regime (~5 epochs) and then frozen** before fusion training. This decouples temporal feature extraction from regression and prevents subject-specific overfitting under LOSO evaluation.

**Component summary:**

| Component | Architecture | Training |
|---|---|---|
| CNN-GRU Encoder | Conv blocks + GRU, embed dim 128 | Adam, lr=3e-4, 100 epochs, 5-loss objective |
| FSQ Tokeniser | Finite Scalar Quantisation, K=8, dim=24 | Adam, lr=3e-4, 50 epochs |
| Causal Transformer | 4 layers, d=128, 4 heads, seq len=32 | AdamW, lr=3e-4, 5 epochs, then **frozen** |
| Fusion MLP | 384 → 128 → 64 → 1, attention pooling | Adam, lr=3e-4, 100 epochs |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/HAIx-Lab/EEGForceFusion.git
cd EEGForceFusion
```

### 2. Create and activate a Python environment

```bash
# Using conda (recommended)
conda create -n eegforcefusion python=3.10
conda activate eegforcefusion

# Or using venv
python -m venv eegforcefusion
source eegforcefusion/bin/activate   # Linux/macOS
eegforcefusion\Scripts\activate      # Windows
```

### 3. Install PyTorch

Install the PyTorch version matching your CUDA toolkit from [pytorch.org](https://pytorch.org/get-started/locally/). For example:

```bash
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

This project uses the **WAY-EEG-GAL** dataset (Luciw et al., 2014), which is publicly available.

**Download:** [https://springernature.figshare.com/collections/WAY_EEG_GAL_Multi_channel_EEG_Recordings_During_3_936_Grasp_and_Lift_Trials_with_Varying_Weight_and_Friction/988376](https://springernature.figshare.com/collections/WAY_EEG_GAL_Multi_channel_EEG_Recordings_During_3_936_Grasp_and_Lift_Trials_with_Varying_Weight_and_Friction/988376)

After downloading, organise the files as follows:

```
EEGForceFusion/
└── dataset/
    ├── P1/
    │   ├── HS_P1_S1.mat
    │   ├── HS_P1_S2.mat
    │   └── ...
    ├── P2/
    │   └── ...
    └── P12/
        └── ...
```

The dataset contains 12 participants (P1–P12) performing grasp-and-lift tasks with EEG recorded at 500 Hz. The script expects `.mat` files in the structure above. Use `--data_dir` to specify a different path.

---

## Usage

Everything runs through a single self-contained script: `eegforcefusion.py`.

### Run the full pipeline

```bash
python eegforcefusion.py --data_dir dataset
```

This runs all 13 stages in order, saving intermediate `.npy` and `.pth` files to the working directory. Each stage checks whether its outputs already exist and skips if so — making the pipeline fully **resumable**.

### Run a single stage

```bash
python eegforcefusion.py --stage dataset          # Stage 1:  load & preprocess EEG
python eegforcefusion.py --stage features         # Stage 2:  extract handcrafted features
python eegforcefusion.py --stage encoder          # Stage 3:  train CNN-GRU encoder
python eegforcefusion.py --stage embeddings       # Stage 4:  generate embeddings
python eegforcefusion.py --stage tokenizer        # Stage 5:  train FSQ tokeniser
python eegforcefusion.py --stage sequences        # Stage 6:  build token sequences
python eegforcefusion.py --stage llm              # Stage 7:  train causal transformer
python eegforcefusion.py --stage offline          # Stage 8:  offline LOSO  → Table III
python eegforcefusion.py --stage realtime         # Stage 9:  real-time LOSO → Table I
python eegforcefusion.py --stage subject_plots    # Stage 10: per-subject plots → Fig 3, Table II
python eegforcefusion.py --stage ablation_epochs  # Stage 11: transformer epoch sweep → Fig 2 (left)
python eegforcefusion.py --stage ablation_grid    # Stage 12: LLM × fusion grid → Fig 2 (right)
python eegforcefusion.py --stage ablation_components  # Stage 13: component ablation → Table IV
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--stage` | `all` | Stage to run (`all` runs the full pipeline in order) |
| `--data_dir` | `dataset` | Path to WAY-EEG-GAL dataset directory |
| `--encoder_epochs` | `100` | CNN-GRU encoder training epochs |
| `--llm_epochs` | `5` | Causal transformer pre-training epochs (reference config: Tr(5)) |

---

## Reproducing Paper Results

All tables and figures are produced directly by the pipeline. The mapping is:

| Paper item | Stage | Command |
|---|---|---|
| Table I — real-time LOSO (5 configs) | Stage 9 | `--stage realtime` |
| Table II — strict LOSO per subject | Stage 10 | `--stage subject_plots` |
| Table III — comparison with prior work | Stage 8 | `--stage offline` |
| Table IV — ablation study | Stage 13 | `--stage ablation_components` |
| Fig 2 (left) — transformer epoch sweep | Stage 11 | `--stage ablation_epochs` |
| Fig 2 (right) — LLM × fusion epoch grid | Stage 12 | `--stage ablation_grid` |
| Fig 3 — qualitative per-subject plots | Stage 10 | `--stage subject_plots` |

The reference configuration is **Tr(5)+F(100)**: 5 transformer pre-training epochs and 100 fusion MLP epochs.

---

## Results

### Table I — Real-Time LOSO (5 configurations)

| Configuration | Mean R² | Std R² | Mean Latency (ms) | Max Latency (ms) |
|---|---|---|---|---|
| Tr(4)+F(50) | 0.788 | 0.084 | 1.91 | 18.45 |
| Tr(7)+F(50) | 0.793 | 0.064 | 2.31 | 18.82 |
| Tr(3)+F(75) | 0.791 | 0.065 | 2.24 | 18.73 |
| **Tr(5)+F(100)** | **0.803** | **0.052** | **2.24** | **17.36** |
| Tr(6)+F(75) | 0.795 | 0.065 | 2.06 | 20.97 |

The narrow mean R² range (0.788–0.803) reflects framework stability rather than sensitivity to hyperparameter choice (Friedman test: χ²(4)=4.48, p=0.345; no significant difference across configurations).

### Table II — Strict LOSO Per Subject (Tr(5)+F(100))

| | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | P11 | P12 | Mean | Std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R² | 0.786 | 0.782 | 0.800 | 0.785 | 0.647 | 0.801 | 0.833 | 0.792 | 0.875 | 0.827 | 0.750 | 0.836 | **0.793** | **0.054** |
| Latency (ms) | 1.70 | 1.66 | 1.68 | 1.71 | 1.57 | 1.60 | 1.59 | 1.69 | 1.67 | 1.67 | 1.71 | 1.65 | **1.66** | — |

### Table III — Comparison with Prior Work

| Model | Type | SS R² | SI (LOSO) R² |
|---|---|---|---|
| Multi-Modal Decoder | CNN-LSTM | 0.457 | — |
| Classifier-Decoder Ensemble | LDA+CNN-LSTM | 0.487 | — |
| Brain-Inspired SNN | SNN | 0.504 | — |
| EEGForceMap + SFLR | LR | 0.261 | 0.156 |
| EEGForceMap + MLR | MLR | 0.425 | 0.356 |
| EEGForceMap + PLSR | PLSR | 0.536 | 0.405 |
| EEGForceMap + NNR | MLP | 0.815 | 0.785 |
| **Proposed (Offline LOSO)** | **Transformer+Fusion** | — | **0.817** |
| **Proposed (Simulated Real-Time LOSO)** | **Transformer+Fusion** | — | **0.793** |

The proposed method surpasses the strongest baseline (EEGForceMap + NNR) by 3.2% in offline LOSO under identical evaluation, with 10/12 subjects individually exceeding the NNR baseline (binomial sign test, *p* = 0.019).

### Table IV — Ablation Study

| Configuration | LOSO R² |
|---|---|
| Encoder (embedding only) | ~0.81 |
| Embedding + Transformer | ~0.78 |
| Token + Transformer | ~0.76 |
| **Fusion (Embedding + Token + Transformer)** | **0.817** |

Encoder embeddings alone already achieve strong performance (R² ∼ 0.81), confirming that the multi-task encoder captures rich force-relevant spatial–spectral information. Applying a supervised transformer to continuous embedding sequences (R² ∼ 0.78) or to discrete token sequences (R² ∼ 0.76) does not exceed this, indicating that temporal modelling over a single representation is prone to inter-subject overfitting under LOSO. The full fusion (R² = 0.817) is comparable to the encoder-only baseline within LOSO variance: **tokenisation and transformer-based temporal modelling preserve decoding accuracy while contributing the compact, frozen, streaming representation used for real-time inference, rather than additional single-window accuracy.**

### Fig 2 — Transformer Epoch Sweep & Fusion Epoch Grid

In the paper, these two plots are combined side-by-side into a single Fig. 2 to save page space. The pipeline still generates them as two separate files:

<table>
  <tr>
    <td align="center"><img src="assets/fig2_transformer_epoch_sweep.png" width="380"/><br/><b>Left</b></td>
    <td align="center"><img src="assets/fig3_fusion_grid.png" width="380"/><br/><b>Right</b></td>
  </tr>
</table>

*Left: Performance peaks at early epochs (approximately 3–7 epochs, R² ≈ 0.788) then degrades monotonically as the transformer memorises subject-specific token distributions that do not transfer. The transformer is frozen after shallow training. Right: Fusion performance across transformer configurations (3–7 epochs) over 0–60 fusion epochs. All configurations reach their operating range (R² ≈ 0.78) within the first 5–10 fusion epochs; beyond this, performance fluctuates within a narrow band (σ ≈ 0.008), consistent with LOSO stochasticity rather than continued learning.*

### Fig 3 — Per-Subject Predictions

In the paper, Fig. 3 shows **6 representative subjects** spanning the observed performance range under strict LOSO: best (P9, P7), average (P3, P8), and worst (P11, P5). Each subplot shows predicted vs. ground-truth force over an 800-sample segment capturing force onset, sustain, and release. For completeness, the pipeline (`--stage subject_plots`) generates plots for **all 12 subjects**; the full gallery is shown below. R² values match Table II.

<table>
  <tr>
    <td align="center"><img src="assets/P1_plot.png" width="260"/><br/><b>P1</b> (R²=0.786)</td>
    <td align="center"><img src="assets/P2_plot.png" width="260"/><br/><b>P2</b> (R²=0.782)</td>
    <td align="center"><img src="assets/P3_plot.png" width="260"/><br/><b>P3</b> (R²=0.800)</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/P4_plot.png" width="260"/><br/><b>P4</b> (R²=0.785)</td>
    <td align="center"><img src="assets/P5_plot.png" width="260"/><br/><b>P5</b> (R²=0.647)</td>
    <td align="center"><img src="assets/P6_plot.png" width="260"/><br/><b>P6</b> (R²=0.801)</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/P7_plot.png" width="260"/><br/><b>P7</b> (R²=0.833)</td>
    <td align="center"><img src="assets/P8_plot.png" width="260"/><br/><b>P8</b> (R²=0.792)</td>
    <td align="center"><img src="assets/P9_plot.png" width="260"/><br/><b>P9</b> (R²=0.875)</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/P10_plot.png" width="260"/><br/><b>P10</b> (R²=0.827)</td>
    <td align="center"><img src="assets/P11_plot.png" width="260"/><br/><b>P11</b> (R²=0.750)</td>
    <td align="center"><img src="assets/P12_plot.png" width="260"/><br/><b>P12</b> (R²=0.836)</td>
  </tr>
</table>

---

## Limitations

- **Encoder trained on all subjects (upper-bound estimate):** In both evaluation settings, the CNN-GRU encoder is trained on all twelve subjects; only the downstream transformer and fusion stages are held out per fold, following the EEGForceMap convention. Reported cross-subject (LOSO) results are therefore an **upper-bound estimate** of subject-independent performance, not a fully subject-independent representation-learning result. Fully subject-independent representation learning remains an open challenge.
- **Single dataset:** Evaluation is on WAY-EEG-GAL only. Generalisation to other EEG datasets, acquisition setups, or electrode configurations has not been tested.
- **Simulated real-time:** The real-time evaluation uses a sliding window buffer on pre-recorded data. Closed-loop deployment introduces additional challenges not captured here, including feedback delay, signal drift, and user adaptation.
- **Subject P5:** Performance for P5 (R² = 0.647) is substantially lower than other subjects, consistent with BCI illiteracy rather than a systematic model failure, as all other subjects achieve R² ≥ 0.75.
- **Token interpretability:** Direct interpretability of the token space with respect to motor-state structure remains an open research direction.

---

## Future Work

- **Fully subject-independent representation learning:** The encoder is currently trained on all subjects, making reported LOSO scores an upper-bound estimate. Learning encoder representations under strict subject-independent conditions remains an open challenge.
- **Richer tokenisation strategies:** Learned vector-quantised (VQ) codebooks or hierarchical discretisation could better align EEG representations with pre-trained neural foundation models. With only twelve subjects the token transformer cannot learn rich sequential statistics; larger EEG corpora may enable transferable sequence priors that a per-window encoder cannot capture.
- **Closed-loop validation:** Deployment in real closed-loop BCI systems with online feedback, adaptive recalibration, and real-time artifact rejection.
- **Multi-dataset generalisation:** Cross-dataset evaluation across diverse EEG acquisition setups and grasp paradigms to assess generalisation beyond WAY-EEG-GAL.
- **Token space interpretability:** Investigating the correspondence between learned FSQ token patterns and underlying neural motor-state structure (e.g., force ramp vs. plateau vs. release phases).
- **Continual adaptation:** Online fine-tuning of the fusion head to adapt to session-to-session non-stationarity without full retraining.

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{turankar2026eegforcefusion,
  title     = {{EEGForceFusion}: Joint Tokenised--Continuous Representation Learning
               for Subject-Independent Grasp Force Decoding},
  author    = {Turankar, Sankalp Sunil and Meena, Yogesh Kumar},
  booktitle = {Proceedings of the IEEE International Conference on Systems,
               Man, and Cybernetics (SMC)},
  year      = {2026},
  url       = {https://github.com/HAIx-Lab/EEGForceFusion}
}
```

---

## Acknowledgements

- **Dataset:** Luciw, M. D. et al. (2014). *Multi-channel EEG recordings during 3,936 grasp and lift trials with varying weight and friction.* Scientific Data, 1, 140047. ([link](https://springernature.figshare.com/collections/WAY_EEG_GAL_Multi_channel_EEG_Recordings_During_3_936_Grasp_and_Lift_Trials_with_Varying_Weight_and_Friction/988376))
- **HAIx Lab:** Human-AI Interaction Laboratory, IIT Gandhinagar ([haix.iitgn.ac.in](https://haix.iitgn.ac.in))
- **Funding:** This study was supported by the IIT Gandhinagar startup grant (IP/IITGN/CSE/YM/2324/05) and the IndiaAI Fellowship (PG251215005117).
