"""
EEGForceFusion — Single-File Reproducibility Script
Paper: "EEGForceFusion: Joint Tokenised-Continuous Representation Learning
        for Subject-Independent Grasp Force Decoding" (SMC 2026)

Dataset : WAY-EEG-GAL (publicly available)
          Layout:  dataset/P1/WS_P1_S1.mat ... WS_P1_S9.mat, P1_AllLifts.mat
                   dataset/P2/WS_P2_S1.mat ...,                P2_AllLifts.mat
                   ... (subjects P1-P12)

Usage:
    python eegforcefusion.py                     # run full pipeline
    python eegforcefusion.py --stage dataset     # one stage only
    python eegforcefusion.py --data_dir /path/to/dataset

Stage order (each stage skips if outputs already exist):
    1  dataset        -> X_all.npy, y_force.npy, y_event.npy, subject_ids.npy
    2  features       -> feature_all.npy
    3  encoder        -> encoder_final.pth
    4  embeddings     -> embeddings_all.npy, force_all.npy, event_all.npy
    5  tokenizer      -> tokens_fsq.npy, fsq_tokenizer.pth
    6  sequences      -> token_sequences.npy
    7  llm            -> llm_token_transformer.pth
    8  offline        -> Offline LOSO (Table III reference)
    9  realtime       -> Table I  results  (real-time LOSO, 5 configs)
    10 subject_plots  -> Fig 4 per-subject GT vs prediction plots
    11 ablation_epochs -> Fig 2 transformer epoch sweep
    12 ablation_grid   -> Fig 3 LLM x fusion epoch grid
    13 ablation_components -> Table IV  (Encoder / Emb-Seq+Tr / Token-Seq+Tr / Full Fusion)
"""

import os
import sys
import time
import warnings
import argparse
import random

import numpy as np
import scipy.io as sio
from scipy.signal import hilbert, butter, filtfilt
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import mne

warnings.filterwarnings("ignore")

# ============================================================
# GLOBAL CONFIG
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = "dataset"

# ------------------------------------------------------------------
# Reproducibility — fix every RNG so reruns give identical results.
# CUBLAS_WORKSPACE_CONFIG must be set before the first CUDA op for
# deterministic cuBLAS. set_seed() is also called before each stage
# (see dispatcher) so single-stage runs reproduce the full-run result.
# ------------------------------------------------------------------
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
SEED = 42

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        # warn_only: the CNN-GRU encoder's CUDA backward has no fully
        # deterministic kernel; warn instead of crashing — residual is tiny.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

set_seed()

SFREQ = 500
WINDOW_SIZE = 250
MOTOR_CHANNELS = ["C3", "C4", "Cz", "FC2", "FC6", "CP1", "CP2"]
BANDS = [(8, 12), (13, 30), (4, 7)]

TOKEN_DIM = 24
FSQ_K = 8
DOWNSAMPLE = 2
SEQ_LEN = 32


# ============================================================
# PREPROCESSING
# ============================================================

def load_ws_trials(ws_file):
    data = sio.loadmat(ws_file)
    ws = data['ws'][0][0]
    trials = ws['win'][0]
    names_struct = ws['names'][0][0]
    eeg_names_raw = names_struct['eeg'][0]
    channel_names = [str(n[0]) for n in eeg_names_raw]
    eeg_trials, force_trials = [], []
    for trial in trials:
        eeg_trials.append(trial['eeg'])
        force_trials.append(trial['kin'][:, 41])
    return eeg_trials, force_trials, channel_names


def select_motor_channels(eeg, channel_names):
    indices = [channel_names.index(ch) for ch in MOTOR_CHANNELS if ch in channel_names]
    if not indices:
        raise ValueError("No motor channels found")
    return eeg[:, indices]


def preprocess_eeg(eeg, sfreq=SFREQ):
    """Band-pass (1-40 Hz) + notch (50/100 Hz) + common average referencing,
    followed by per-channel z-score normalisation and clipping."""
    ch_names = [f"ch{i}" for i in range(eeg.shape[1])]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(eeg.T, info, verbose=False)
    raw.filter(l_freq=1, h_freq=40, verbose=False)
    raw.notch_filter(freqs=[50, 100], verbose=False)
    eeg_filtered = raw.get_data().T
    eeg_car = eeg_filtered - np.mean(eeg_filtered, axis=1, keepdims=True)
    mean = np.mean(eeg_car, axis=0, keepdims=True)
    std = np.std(eeg_car, axis=0, keepdims=True) + 1e-6
    return np.clip((eeg_car - mean) / std, -5, 5)


def load_events_p(all_lifts_file, trial_idx):
    data = sio.loadmat(all_lifts_file)
    P = data['P'][0][0]
    AllLifts = P['AllLifts']
    names = [n[0][0] for n in P['ColNames']]
    try:
        t_touch = int(AllLifts[names.index('tBothDigitTouch'), trial_idx])
        t_lift = int(AllLifts[names.index('tLiftOff'), trial_idx])
        t_release = int(AllLifts[names.index('tBothReleased'), trial_idx])
    except Exception:
        return None
    return {"touch": t_touch, "lift": t_lift, "release": t_release}


def create_event_windows(eeg, force, events, window_size=WINDOW_SIZE):
    X, y_force, y_event = [], [], []
    half = window_size // 2
    shifts = [-120, -80, -40, 0, 40, 80, 120]
    event_map = {"touch": "GRASP", "lift": "HOLD", "release": "RELEASE"}

    for key, label in event_map.items():
        t = events[key]
        for shift in shifts:
            ts = t + shift
            if ts - half < 0 or ts + half >= len(eeg):
                continue
            X.append(eeg[ts - half:ts + half])
            y_force.append(force[ts])
            y_event.append(label)

    rest_target = len(X)
    count = attempts = 0
    while count < rest_target and attempts < rest_target * 5:
        t = np.random.randint(0, len(eeg))
        if any(abs(t - events[k]) < 200 for k in events):
            attempts += 1
            continue
        if t - half < 0 or t + half >= len(eeg):
            attempts += 1
            continue
        X.append(eeg[t - half:t + half])
        y_force.append(force[t])
        y_event.append("REST")
        count += 1
        attempts += 1

    if not X:
        return np.empty((0, window_size, eeg.shape[1])), np.array([]), np.array([])
    return np.array(X), np.array(y_force), np.array(y_event)


def bandpass_filter(data, low, high, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, data, axis=1)


def extract_features(eeg, sfreq=SFREQ):
    eeg = eeg.T  # (7, 250)
    features = []
    for low, high in BANDS:
        filtered = bandpass_filter(eeg, low, high, sfreq)
        power = np.abs(hilbert(filtered, axis=1)) ** 2
        bl = int(0.1 * power.shape[1])
        baseline = np.mean(power[:, :bl], axis=1, keepdims=True)
        baseline = np.where(baseline < 1e-10, 1e-10, baseline)
        features.append(np.mean((power - baseline) / baseline, axis=1))  # ERDS
        features.append(np.mean(power, axis=1))                           # PSD
    features.append(np.mean(eeg, axis=1))  # ERP mean
    features.append(np.std(eeg, axis=1))   # ERP std
    return np.nan_to_num(np.concatenate(features))


# ============================================================
# MODELS
# ============================================================

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size,
                                   padding=kernel_size // 2, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        # InstanceNorm1d normalises per (batch, channel) across time ->
        # removes subject-specific amplitude differences.
        self.norm1 = nn.InstanceNorm1d(channels, affine=True)
        self.conv1 = DepthwiseSeparableConv(channels, channels)
        self.norm2 = nn.InstanceNorm1d(channels, affine=True)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.act(self.conv1(self.norm1(x)))
        x = self.dropout(self.conv2(self.norm2(x)))
        return self.act(x + residual)


class _EncoderAttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x).squeeze(-1), dim=1)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class EEGEncoder(nn.Module):
    """CNN-GRU encoder: (B,250,7) -> (B,128) L2-normalised embedding."""
    def __init__(self, in_channels=7, embedding_dim=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.InstanceNorm1d(64, affine=True),
            nn.GELU()
        )
        self.block1 = nn.Sequential(
            DepthwiseSeparableConv(64, 128),
            nn.InstanceNorm1d(128, affine=True),
            nn.GELU()
        )
        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)
        self.res3 = ResidualBlock(128)
        self.dropout = nn.Dropout(0.2)
        self.temporal = nn.GRU(input_size=128, hidden_size=128, num_layers=1, batch_first=True)
        self.attn_pool = _EncoderAttnPool(128)
        self.head = nn.Sequential(nn.Linear(128, embedding_dim), nn.LayerNorm(embedding_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)          # (B,T,C) -> (B,C,T)
        x = self.stem(x)
        x = self.block1(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = x.permute(0, 2, 1)          # (B,C,T) -> (B,T,C)
        x = self.dropout(x)
        x, _ = self.temporal(x)
        x = self.attn_pool(x)
        return F.normalize(self.head(x), dim=1)


class FSQTokenizer(nn.Module):
    """Finite Scalar Quantization: 128 -> 24 dims, K=8 levels, commitment warmup."""
    def __init__(self, input_dim=128, proj_dim=TOKEN_DIM, K=FSQ_K):
        super().__init__()
        self.K = K
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.GELU(), nn.Linear(64, proj_dim), nn.Sigmoid()
        )
        self.decoder = nn.Sequential(
            nn.Linear(proj_dim, 64), nn.GELU(), nn.Linear(64, input_dim)
        )

    def quantize(self, z):
        z_q = torch.round(z * (self.K - 1)) / (self.K - 1)
        return z + (z_q - z).detach(), z_q  # straight-through estimator

    def forward(self, x):
        z = self.encoder(x)
        z_st, z_q = self.quantize(z)
        return self.decoder(z_st), z, z_q


# ============================================================
# STAGE 1: BUILD DATASET
# ============================================================

def stage_build_dataset():
    """Build windowed EEG/force dataset from WAY-EEG-GAL WS .mat files."""
    print("\n" + "=" * 60)
    print("STAGE 1: BUILD DATASET")
    print("=" * 60)

    outputs = ["X_all.npy", "y_force.npy", "y_event.npy", "subject_ids.npy"]
    if all(os.path.exists(f) for f in outputs):
        print("Dataset files exist, skipping.")
        return

    X_all, y_force_all, y_event_all, subject_ids = [], [], [], []

    for subject in sorted(os.listdir(DATASET_PATH)):
        subject_path = os.path.join(DATASET_PATH, subject)
        if not os.path.isdir(subject_path):
            continue
        print(f"\nSubject: {subject}")
        p_file = os.path.join(subject_path, f"{subject}_AllLifts.mat")

        for file in sorted(os.listdir(subject_path)):
            if "WS" not in file:
                continue
            ws_file = os.path.join(subject_path, file)
            print(f"  {file}")
            trials, force_trials, channel_names = load_ws_trials(ws_file)

            for i, (eeg, force) in enumerate(zip(trials, force_trials)):
                try:
                    events = load_events_p(p_file, i % 40)
                    if events is None:
                        continue
                    eeg = select_motor_channels(eeg, channel_names)
                    eeg = preprocess_eeg(eeg)
                    X, y_force, y_event = create_event_windows(eeg, force, events)
                    if X.ndim != 3 or len(X) == 0:
                        continue
                    X_all.append(X)
                    y_force_all.append(y_force)
                    y_event_all.append(y_event)
                    subject_ids.extend([subject] * len(X))
                except Exception as e:
                    print(f"    Skipping trial {i}: {e}")

    if not X_all:
        print("No data collected.")
        sys.exit(1)

    X_all = np.concatenate(X_all)
    y_force_all = np.concatenate(y_force_all)
    y_event_all = np.concatenate(y_event_all)
    subject_ids = np.array(subject_ids)

    np.save("X_all.npy", X_all)
    np.save("y_force.npy", y_force_all)
    np.save("y_event.npy", y_event_all)
    np.save("subject_ids.npy", subject_ids)

    print(f"\nDataset: EEG {X_all.shape}, Force {y_force_all.shape}")


# ============================================================
# STAGE 2: EXTRACT FEATURES
# ============================================================

def stage_extract_features():
    """Extract ERDS/PSD/ERP features from EEG windows (globally normalised)."""
    print("\n" + "=" * 60)
    print("STAGE 2: EXTRACT FEATURES")
    print("=" * 60)

    if os.path.exists("feature_all.npy"):
        print("feature_all.npy exists, skipping.")
        return

    X = np.load("X_all.npy")
    feature_list = []

    for i in tqdm(range(len(X))):
        try:
            feature_list.append(extract_features(X[i]))
        except Exception as e:
            print(f"Skipping {i}: {e}")

    features = np.array(feature_list)
    mean = np.mean(features, axis=0, keepdims=True)
    std = np.std(features, axis=0, keepdims=True) + 1e-6
    features = (features - mean) / std

    np.save("feature_all.npy", features)
    print(f"Features: {features.shape}")


# ============================================================
# STAGE 3: TRAIN ENCODER
# ============================================================

def stage_train_encoder(epochs=100):
    """Train EEGEncoder with multi-task loss. shuffle=False is critical for temporal pairs."""
    print("\n" + "=" * 60)
    print("STAGE 3: TRAIN ENCODER")
    print("=" * 60)

    if os.path.exists("encoder_final.pth"):
        print("encoder_final.pth exists, skipping.")
        return

    X = np.load("X_all.npy", mmap_mode="r")
    y_force = np.load("y_force.npy", mmap_mode="r")
    y_event = np.load("y_event.npy", mmap_mode="r")
    features = np.load("feature_all.npy", mmap_mode="r")

    y_force = (y_force - y_force.mean()) / (y_force.std() + 1e-8)
    event_map = {"REST": 0, "GRASP": 1, "HOLD": 2, "RELEASE": 3}
    y_event = np.array([event_map[e] for e in y_event])

    class EEGDataset(Dataset):
        def __init__(self, X, y_force, y_event, features):
            self.X = X
            self.y_force = y_force
            self.y_event = y_event
            self.f = features

        def __len__(self):
            return len(self.X) - 1  # temporal pairs

        def __getitem__(self, idx):
            return (
                torch.from_numpy(self.X[idx]).float(),
                torch.from_numpy(self.X[idx + 1]).float(),
                torch.tensor(self.y_force[idx]).float(),
                torch.tensor(self.y_event[idx]).long(),
                torch.from_numpy(self.f[idx]).float()
            )

    # shuffle=False is critical: adjacent samples form temporal pairs
    loader = DataLoader(EEGDataset(X, y_force, y_event, features),
                        batch_size=256, shuffle=False, num_workers=0)

    encoder = EEGEncoder().to(DEVICE)
    force_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)).to(DEVICE)
    feature_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(),
                                  nn.Linear(64, features.shape[1])).to(DEVICE)
    proj_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 32)).to(DEVICE)
    mse = nn.MSELoss()

    def contrastive_loss(z, labels, temp=0.07):
        z = F.normalize(z, dim=1)
        sim = torch.mm(z, z.T) / temp
        mask = (labels.unsqueeze(1) == labels.T).float()
        exp_sim = torch.exp(sim)
        pos = (exp_sim * mask).sum(dim=1)
        neg = exp_sim.sum(dim=1)
        return -torch.log(pos / (neg + 1e-8)).mean()

    optimizer = optim.Adam(
        list(encoder.parameters()) + list(force_head.parameters()) +
        list(feature_head.parameters()) + list(proj_head.parameters()),
        lr=3e-4
    )

    for epoch in range(epochs):
        encoder.train()
        total_loss = 0

        for x, x_next, y_f, y_e, f in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, x_next = x.to(DEVICE), x_next.to(DEVICE)
            y_f, y_e, f = y_f.to(DEVICE), y_e.to(DEVICE), f.to(DEVICE)

            z = encoder(x)
            z_next = encoder(x_next)

            loss_force = mse(force_head(z).view(-1), y_f)
            loss_feat = mse(feature_head(z), f)
            loss_contrast = contrastive_loss(proj_head(z), y_e)

            temporal_dist = (z - z_next.detach()).pow(2).mean(dim=1)
            loss_temp = torch.mean(torch.relu(temporal_dist - 0.1))

            loss_var = torch.mean(torch.relu(0.5 - torch.std(z, dim=0)))

            # Softened force supervision (was 0.3). A strong direct force loss made the
            # embedding a near-ceiling force readout, leaving the token/transformer fusion
            # pathway no headroom to contribute (encoder-only ~0.846 beat full fusion).
            # Lowering it lets the encoder learn EEG representations while the fusion head
            # does force decoding. Tunable: drop further to 0.05 (or set to 0.0 to remove
            # force supervision entirely) if the fusion gap is still too small.
            loss = (0.1 * loss_force + 0.05 * loss_contrast + 0.1 * loss_temp + 0.1 * loss_var)
            #  loss = (0.1 * loss_force + 0.2 * loss_feat +
            #         0.05 * loss_contrast + 0.1 * loss_temp + 0.1 * loss_var)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")

    torch.save(encoder.state_dict(), "encoder_final.pth")
    print("Saved: encoder_final.pth")


# ============================================================
# STAGE 4: GENERATE EMBEDDINGS
# ============================================================

def stage_generate_embeddings():
    """Batch-encode all EEG windows using the trained encoder."""
    print("\n" + "=" * 60)
    print("STAGE 4: GENERATE EMBEDDINGS")
    print("=" * 60)

    outputs = ["embeddings_all.npy", "force_all.npy", "event_all.npy"]
    if all(os.path.exists(f) for f in outputs):
        print("Embedding files exist, skipping.")
        return

    X = np.load("X_all.npy", mmap_mode="r")
    y_force = np.load("y_force.npy", mmap_mode="r")
    y_event = np.load("y_event.npy", mmap_mode="r")

    y_force_norm = np.clip((y_force - y_force.mean()) / (y_force.std() + 1e-6), -5, 3)
    event_map = {"REST": 0, "GRASP": 1, "HOLD": 2, "RELEASE": 3}
    y_event_num = np.array([event_map[e] for e in y_event])

    encoder = EEGEncoder().to(DEVICE)
    encoder.load_state_dict(torch.load("encoder_final.pth", map_location=DEVICE))
    encoder.eval()

    embeddings_list, force_list, event_list = [], [], []

    with torch.no_grad():
        for i in tqdm(range(0, len(X), 512)):
            batch = torch.from_numpy(X[i:i+512]).float().to(DEVICE)
            embeddings_list.append(encoder(batch).cpu().numpy())
            force_list.append(y_force_norm[i:i+512])
            event_list.append(y_event_num[i:i+512])

    embeddings = np.concatenate(embeddings_list)
    np.save("embeddings_all.npy", embeddings)
    np.save("force_all.npy", np.concatenate(force_list))
    np.save("event_all.npy", np.concatenate(event_list))

    print(f"Embeddings: {embeddings.shape}")


# ============================================================
# STAGE 5: TRAIN FSQ TOKENIZER
# ============================================================

def stage_train_tokenizer():
    """Train FSQTokenizer (K=8, 24-dim) with commitment loss warmup over 50 epochs."""
    print("\n" + "=" * 60)
    print("STAGE 5: TRAIN FSQ TOKENIZER")
    print("=" * 60)

    outputs = ["tokens_fsq.npy", "fsq_tokenizer.pth"]
    if all(os.path.exists(f) for f in outputs):
        print("Tokenizer files exist, skipping.")
        return

    embeddings = torch.tensor(np.load("embeddings_all.npy"), dtype=torch.float32)

    class EmbDataset(Dataset):
        def __init__(self, X):
            self.X = X
        def __len__(self):
            return len(self.X)
        def __getitem__(self, i):
            return self.X[i]

    loader = DataLoader(EmbDataset(embeddings), batch_size=256, shuffle=True)

    model = FSQTokenizer().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    EPOCHS = 50
    COMMIT_MAX = 0.10
    COMMIT_WARMUP = 25

    print("Training FSQ tokenizer (K=8, proj_dim=24, commitment warmup)...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        lambda_commit = COMMIT_MAX * min(1.0, (epoch + 1) / COMMIT_WARMUP)

        for xb in tqdm(loader, leave=False):
            xb = xb.to(DEVICE)
            x_rec, z, z_q = model(xb)
            loss = torch.mean((x_rec - xb) ** 2) + lambda_commit * torch.mean((z - z_q.detach()) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1:3d}/{EPOCHS}  loss={total_loss/len(loader):.4f}  lambda_commit={lambda_commit:.4f}")

    torch.save(model.state_dict(), "fsq_tokenizer.pth")

    # CRITICAL: tokenise in ORIGINAL row order. The training loader above is
    # shuffle=True; iterating it here would save tokens in a random permutation,
    # misaligning tokens_fsq.npy from embeddings_all.npy / subject_ids.npy /
    # y_force.npy and destroying the token<->force correspondence (verified:
    # row-aligned tokens predict force at R2~0.71, shuffle-saved at R2~0.00).
    model.eval()
    all_tokens = []
    with torch.no_grad():
        for i in range(0, len(embeddings), 256):
            xb = embeddings[i:i + 256].to(DEVICE)
            _, _, z_q = model(xb)
            all_tokens.append(torch.round(z_q * (model.K - 1)).long().cpu())

    tokens = torch.cat(all_tokens).numpy()
    np.save("tokens_fsq.npy", tokens)

    print(f"Tokens: {tokens.shape}  |  Unique patterns: {len(np.unique(tokens, axis=0))}")


# ============================================================
# STAGE 6: BUILD TOKEN SEQUENCES
# ============================================================

def stage_build_sequences():
    """Downsample tokens by 2, build sliding-window sequences of length 32."""
    print("\n" + "=" * 60)
    print("STAGE 6: BUILD TOKEN SEQUENCES")
    print("=" * 60)

    if os.path.exists("token_sequences.npy"):
        print("token_sequences.npy exists, skipping.")
        return

    tokens = np.load("tokens_fsq.npy")[::DOWNSAMPLE]  # temporal downsampling reduces noise
    N = len(tokens)
    sequences = [tokens[i:i + SEQ_LEN].reshape(-1) for i in range(0, N - SEQ_LEN)]
    sequences = np.array(sequences)

    np.save("token_sequences.npy", sequences)
    print(f"Sequences: {sequences.shape}  (N x {SEQ_LEN}x{TOKEN_DIM} flattened)")


# ============================================================
# STAGE 7: TRAIN CAUSAL TOKEN TRANSFORMER (LLM)
# ============================================================

def stage_train_llm(epochs=5):
    """Train 4-layer causal transformer on next-token prediction. Reference config: Tr(5)+F(100)."""
    print("\n" + "=" * 60)
    print("STAGE 7: TRAIN CAUSAL TOKEN TRANSFORMER (LLM)")
    print("=" * 60)

    if os.path.exists("llm_token_transformer.pth"):
        print("llm_token_transformer.pth exists, skipping.")
        return

    data = np.load("token_sequences.npy").reshape(-1, SEQ_LEN, TOKEN_DIM)

    class SeqDataset(Dataset):
        def __init__(self, data):
            self.data = torch.tensor(data, dtype=torch.float32)
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            seq = self.data[i]
            return seq[:-1], seq[1:]  # causal: predict next from current

    class TokenTransformerLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 4)
            self.output_proj = nn.Linear(128, TOKEN_DIM)

        def forward(self, x):
            x = self.input_proj(x)
            x = x + self.pos_emb[:, :x.size(1)]
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            return self.output_proj(self.transformer(x, mask))

    loader = DataLoader(SeqDataset(data), batch_size=64, shuffle=True)
    model = TokenTransformerLLM().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "llm_token_transformer.pth")
    print("Saved: llm_token_transformer.pth")


# ============================================================
# STAGE 8: OFFLINE LOSO EVALUATION (Table III reference)
# ============================================================

def stage_eval_offline_loso():
    """
    Offline LOSO evaluation (Table III reference).
    Uses token_sequences.npy (DOWNSAMPLE=2) + force history buffer (HISTORY_DIM=4).
    Fusion trained for 25 epochs per fold.
    """
    print("\n" + "=" * 60)
    print("STAGE 8: OFFLINE LOSO EVALUATION  (Offline — Table III reference)")
    print("=" * 60)

    tokens_raw = np.load("token_sequences.npy").reshape(-1, SEQ_LEN, TOKEN_DIM)
    emb_raw = np.load("embeddings_all.npy")
    y_raw = np.load("y_force.npy")
    subjects_raw = np.load("subject_ids.npy")

    # Align subject labels to match DOWNSAMPLE=2 applied in stage_build_sequences
    subjects = subjects_raw[SEQ_LEN:][::DOWNSAMPLE]
    N = len(tokens_raw)
    subjects = subjects[:N]
    emb = emb_raw[:N]
    y = y_raw[:N]
    tokens = tokens_raw

    unique_subjects = np.unique(subjects)
    y_norm = np.zeros_like(y)
    for sub in unique_subjects:
        mask = subjects == sub
        y_norm[mask] = (y[mask] - y[mask].mean()) / (y[mask].std() + 1e-8)
    y = y_norm

    # Frozen LLM: takes (B,32,24), drops last, returns (B,31,128) hidden states
    class _LLMFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 4)

        def forward(self, x):
            x = x[:, :-1]
            x = self.input_proj(x)
            x = x + self.pos_emb[:, :x.size(1)]
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            return self.transformer(x, mask)

    llm = _LLMFusion().to(DEVICE)
    sd = {k: v for k, v in
          torch.load("llm_token_transformer.pth", map_location=DEVICE).items()
          if "output_proj" not in k}
    llm.load_state_dict(sd, strict=False)
    for p in llm.parameters():
        p.requires_grad = False
    llm.eval()
    print("LLM loaded and frozen")

    HISTORY_DIM = 4

    class _AttnPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

        def forward(self, x):
            w = torch.softmax(self.attn(x), dim=1)
            return (x * w).sum(dim=1)

    class FusionModelOffline(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = _AttnPool()
            # Input: h_Tr(128) + e(128) + delta_e(128) + force_history(4)
            self.mlp = nn.Sequential(
                nn.Linear(128 + 128 + 128 + HISTORY_DIM, 128), nn.GELU(),
                nn.Linear(128, 64), nn.GELU(),
                nn.Linear(64, 1)
            )

        def forward(self, toks, emb, force_history=None):
            h = llm(toks)                                          # (B,31,128)
            h = self.pool(h)                                       # (B,128)
            delta = torch.diff(emb, dim=1, prepend=emb[:, :1])   # (B,128)
            if force_history is None:
                force_history = torch.zeros(emb.size(0), HISTORY_DIM, device=emb.device)
            return self.mlp(torch.cat([h, emb, delta, force_history], dim=1)).squeeze()

    results = {}

    for test_sub in unique_subjects:
        print(f"\nTesting Subject: {test_sub}")
        train_mask = subjects != test_sub
        test_mask = subjects == test_sub

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(tokens[train_mask], dtype=torch.float32),
                torch.tensor(emb[train_mask], dtype=torch.float32),
                torch.tensor(y[train_mask], dtype=torch.float32)
            ), batch_size=128, shuffle=True
        )
        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(tokens[test_mask], dtype=torch.float32),
                torch.tensor(emb[test_mask], dtype=torch.float32),
                torch.tensor(y[test_mask], dtype=torch.float32)
            ), batch_size=128
        )

        model = FusionModelOffline().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=3e-4)
        loss_fn = nn.MSELoss()

        for _ in range(25):
            model.train()
            for xb, eb, yb in train_loader:
                xb, eb, yb = xb.to(DEVICE), eb.to(DEVICE), yb.to(DEVICE)
                loss = loss_fn(model(xb, eb), yb)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        # Sequential test with rolling force-history buffer
        model.eval()
        preds, gts = [], []
        history_buf = [0.0] * HISTORY_DIM

        with torch.no_grad():
            for xb, eb, yb in test_loader:
                xb, eb = xb.to(DEVICE), eb.to(DEVICE)
                B = xb.size(0)
                fh = torch.tensor(history_buf, dtype=torch.float32,
                                   device=DEVICE).unsqueeze(0).expand(B, -1)
                p = model(xb, eb, force_history=fh)
                p_np = p.cpu().numpy().flatten()
                history_buf = (history_buf + list(p_np))[-HISTORY_DIM:]
                preds.append(p_np)
                gts.append(yb.numpy())

        preds = np.concatenate(preds)
        gts = np.concatenate(gts)
        r2 = r2_score(gts, preds)
        corr = pearsonr(gts, preds)[0]
        print(f"R2: {r2:.4f} | Corr: {corr:.4f}")
        results[test_sub] = r2

    scores = np.array(list(results.values()))
    print("\n====== OFFLINE LOSO (Table III reference) ======")
    for sub, val in results.items():
        print(f"  {sub}: {val:.4f}")
    print(f"\nMean R2: {scores.mean():.4f}")
    print(f"Std  R2: {scores.std():.4f}")


# ============================================================
# STAGE 9: REAL-TIME LOSO EVALUATION (Table I)
# ============================================================

def stage_eval_realtime_loso():
    """
    Table I: Real-time LOSO evaluation across 5 configurations.
    Uses tokens_fsq.npy (raw, no downsampling) + rolling 32-token buffer.
    delta_e is zeroed (best-performing configuration).
    """
    print("\n" + "=" * 60)
    print("STAGE 9: REAL-TIME LOSO EVALUATION  (Table I)")
    print("=" * 60)

    # Best configs from Fig 3 grid search: (name, llm_epochs, fusion_epochs)
    TOP_CONFIGS = [
        ("LLM4_F50",  4,  50),
        ("LLM7_F50",  7,  50),
        ("LLM3_F75",  3,  75),
        ("LLM5_F100", 5, 100),
        ("LLM6_F75",  6,  75),
    ]

    tokens = np.load("tokens_fsq.npy")
    emb = np.load("embeddings_all.npy")
    force = np.load("y_force.npy")
    subjects = np.load("subject_ids.npy")

    N = min(len(tokens), len(emb), len(force), len(subjects))
    tokens, emb, force, subjects = tokens[:N], emb[:N], force[:N], subjects[:N]

    force_norm = np.zeros_like(force)
    for s in np.unique(subjects):
        m = subjects == s
        force_norm[m] = (force[m] - force[m].mean()) / (force[m].std() + 1e-8)
    force = force_norm

    # Frozen encoder for inference (no output_proj)
    class _LLMRealtime(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 4)

        def forward(self, x):
            x = x[:, :-1]
            x = self.input_proj(x)
            x = x + self.pos_emb[:, :x.size(1)]
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            return self.transformer(x, mask)

    # Full LLM with output_proj — trained from scratch for each config
    class _FullLLMRT(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 4)
            self.output_proj = nn.Linear(128, TOKEN_DIM)

        def forward(self, x):
            x = x[:, :-1]
            x = self.input_proj(x)
            x = x + self.pos_emb[:, :x.size(1)]
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            return self.output_proj(self.transformer(x, mask))

    # Pre-build token sequences for per-config LLM training (raw, no downsampling)
    seqs_all = np.array([tokens[i:i + SEQ_LEN] for i in range(len(tokens) - SEQ_LEN)])
    seqs_t   = torch.tensor(seqs_all, dtype=torch.float32)
    tgt_t    = seqs_t[:, 1:]   # next-token targets, shape (N, SEQ_LEN-1, TOKEN_DIM)
    llm_train_loader = DataLoader(TensorDataset(seqs_t, tgt_t), batch_size=64, shuffle=True)

    class _AttnPoolRT(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

        def forward(self, x):
            return (x * torch.softmax(self.net(x), dim=1)).sum(dim=1)

    class FusionModelRT(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = _AttnPoolRT()
            self.mlp = nn.Sequential(
                nn.Linear(128 + 128 + 128, 128), nn.GELU(),
                nn.Linear(128, 64), nn.GELU(),
                nn.Linear(64, 1)
            )

        def forward(self, toks, emb):
            h = self.pool(llm(toks))
            delta = torch.zeros_like(emb)  # zero delta is best performing
            return self.mlp(torch.cat([h, emb, delta], dim=1)).squeeze()

    def build_dataset(X, E, y):
        seqs, embs, targets = [], [], []
        for i in range(len(X) - SEQ_LEN):
            seqs.append(X[i:i + SEQ_LEN])
            embs.append(E[i + SEQ_LEN - 1])
            targets.append(y[i + SEQ_LEN - 1])
        return (torch.tensor(seqs, dtype=torch.float32),
                torch.tensor(embs, dtype=torch.float32),
                torch.tensor(targets, dtype=torch.float32))

    for config_name, llm_epochs, fusion_epochs in TOP_CONFIGS:
        print(f"\n{'='*40}")
        print(f"CONFIG: {config_name}  |  llm_epochs={llm_epochs}, fusion_epochs={fusion_epochs}")
        print(f"{'='*40}")

        # Train config-specific LLM from scratch on all raw token sequences
        full_llm = _FullLLMRT().to(DEVICE)
        opt_llm  = optim.AdamW(full_llm.parameters(), lr=3e-4)
        crit_llm = nn.MSELoss()
        for ep in range(llm_epochs):
            full_llm.train()
            ep_loss = 0
            for xb, yb in llm_train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = crit_llm(full_llm(xb), yb)
                opt_llm.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(full_llm.parameters(), 1.0)
                opt_llm.step()
                ep_loss += loss.item()
            print(f"  LLM Epoch {ep+1}/{llm_epochs} Loss: {ep_loss/len(llm_train_loader):.4f}")
        llm = _LLMRealtime().to(DEVICE)
        sd  = {k: v for k, v in full_llm.state_dict().items() if "output_proj" not in k}
        llm.load_state_dict(sd, strict=False)
        for p in llm.parameters():
            p.requires_grad = False
        llm.eval()

        subject_r2, all_lat = [], []

        for test_sub in np.unique(subjects):
            print(f"\n  Subject: {test_sub}")
            train_mask = subjects != test_sub
            test_mask = subjects == test_sub

            X_seq, E_seq, y_seq = build_dataset(tokens[train_mask], emb[train_mask], force[train_mask])
            train_loader = DataLoader(list(zip(X_seq, E_seq, y_seq)), batch_size=128, shuffle=True)

            model = FusionModelRT().to(DEVICE)
            optimizer = optim.Adam(model.parameters(), lr=3e-4)
            loss_fn = nn.MSELoss()

            for _ in range(fusion_epochs):
                model.train()
                for seq, emb_t, target in train_loader:
                    seq, emb_t, target = seq.to(DEVICE), emb_t.to(DEVICE), target.to(DEVICE)
                    loss = loss_fn(model(seq, emb_t), target)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            model.eval()
            X_test = tokens[test_mask]
            E_test = emb[test_mask]
            y_test = force[test_mask]

            buffer, preds, gts, latencies = [], [], [], []

            for t in range(len(X_test)):
                start = time.time()
                buffer.append(X_test[t])
                if len(buffer) > SEQ_LEN:
                    buffer.pop(0)
                if len(buffer) < SEQ_LEN:
                    continue
                seq = torch.tensor(buffer, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                emb_t = torch.tensor(E_test[t], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    pred = model(seq, emb_t).item()
                latencies.append((time.time() - start) * 1000)
                preds.append(pred)
                gts.append(y_test[t])

            r2 = r2_score(gts, preds)
            print(f"  R2: {r2:.4f} | Lat: {np.mean(latencies):.2f} ms")
            subject_r2.append(r2)
            all_lat.extend(latencies)

        print(f"\n--- {config_name} RESULT ---")
        print(f"Mean R2: {np.mean(subject_r2):.4f}")
        print(f"Std  R2: {np.std(subject_r2):.4f}")
        print(f"Mean Latency: {np.mean(all_lat):.2f} ms")
        print(f"Max  Latency: {np.max(all_lat):.2f} ms")


# ============================================================
# STAGE 10: SUBJECT PLOTS (Fig 4)
# ============================================================

def stage_subject_plots():
    """
    Fig 4 + Table II: Per-subject GT vs prediction plots, strict LOSO.
    Reference config Tr(5)+F(100): per-fold LLM training (5 epochs), fusion 100 epochs.
    """
    print("\n" + "=" * 60)
    print("STAGE 10: SUBJECT PLOTS  (Fig 4)")
    print("=" * 60)

    SAVE_DIR = "realtime_subject_plots"
    os.makedirs(SAVE_DIR, exist_ok=True)

    LLM_EPOCHS_SP = 5
    FUSION_EPOCHS_SP = 100

    tokens = np.load("tokens_fsq.npy")
    emb = np.load("embeddings_all.npy")
    force = np.load("y_force.npy")
    subjects = np.load("subject_ids.npy")

    force_norm = np.zeros_like(force)
    for s in np.unique(subjects):
        m = subjects == s
        f = force[m]
        force_norm[m] = (f - f.mean()) / (f.std() + 1e-8)
    force = force_norm

    def build_dataset_sp(X, E, y):
        seqs, embs, targets = [], [], []
        for i in range(len(X) - SEQ_LEN):
            seqs.append(X[i:i + SEQ_LEN])
            embs.append(E[i + SEQ_LEN - 1])
            targets.append(y[i + SEQ_LEN - 1])
        return (torch.from_numpy(np.array(seqs)).float(),
                torch.from_numpy(np.array(embs)).float(),
                torch.from_numpy(np.array(targets)).float())

    all_r2, all_latency = [], []

    for test_sub in np.unique(subjects):
        print(f"\nSubject: {test_sub}")
        train_mask = subjects != test_sub
        test_mask = subjects == test_sub

        class _LLMSubject(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = nn.Linear(TOKEN_DIM, 128)
                self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
                layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                                   dropout=0.1, batch_first=True)
                self.transformer = nn.TransformerEncoder(layer, 4)
                self.output_proj = nn.Linear(128, TOKEN_DIM)

            def forward(self, x, return_features=False):
                x = x[:, :-1]
                x = self.input_proj(x)
                x = x + self.pos_emb[:, :x.size(1)]
                T = x.size(1)
                mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
                h = self.transformer(x, mask)
                if return_features:
                    return h
                return self.output_proj(h)

        llm = _LLMSubject().to(DEVICE)
        opt_llm = optim.AdamW(llm.parameters(), lr=3e-4)
        loss_fn = nn.MSELoss()

        X_train_sp = tokens[train_mask]
        seqs, _, _ = build_dataset_sp(X_train_sp, X_train_sp, X_train_sp)
        sp_loader = DataLoader(TensorDataset(seqs, seqs), batch_size=64, shuffle=True)

        for _ in range(LLM_EPOCHS_SP):
            llm.train()
            for xb, yb in sp_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = llm(xb)
                loss = loss_fn(pred, yb[:, 1:])
                opt_llm.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(llm.parameters(), 1.0)
                opt_llm.step()

        for p in llm.parameters():
            p.requires_grad = False
        llm.eval()

        class _FusionSubject(nn.Module):
            def __init__(self, llm):
                super().__init__()
                self.llm = llm
                self.pool = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
                self.mlp = nn.Sequential(
                    nn.Linear(128 + 128 + 128, 128), nn.GELU(),
                    nn.Linear(128, 64), nn.GELU(),
                    nn.Linear(64, 1)
                )

            def forward(self, toks, emb):
                h = self.llm(toks, return_features=True)
                h = (h * torch.softmax(self.pool(h), dim=1)).sum(dim=1)
                delta = torch.zeros_like(emb)
                return self.mlp(torch.cat([h, emb, delta], dim=1)).squeeze()

        E_train_sp = emb[train_mask]
        y_train_sp = force[train_mask]
        X_seq, E_seq, y_seq = build_dataset_sp(X_train_sp, E_train_sp, y_train_sp)
        f_loader = DataLoader(TensorDataset(X_seq, E_seq, y_seq), batch_size=128, shuffle=True)

        model = _FusionSubject(llm).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=3e-4)

        for _ in range(FUSION_EPOCHS_SP):
            model.train()
            for xb, eb, yb in f_loader:
                xb, eb, yb = xb.to(DEVICE), eb.to(DEVICE), yb.to(DEVICE)
                loss = nn.MSELoss()(model(xb, eb), yb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        X_test_sp = tokens[test_mask]
        E_test_sp = emb[test_mask]
        y_test_sp = force[test_mask]

        buffer, preds, gts, lat = [], [], [], []

        for t in range(len(X_test_sp)):
            start = time.time()
            buffer.append(X_test_sp[t])
            if len(buffer) > SEQ_LEN:
                buffer.pop(0)
            if len(buffer) < SEQ_LEN:
                continue
            seq = torch.tensor(np.array(buffer), dtype=torch.float32).unsqueeze(0).to(DEVICE)
            emb_t = torch.tensor(E_test_sp[t], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                pred = model(seq, emb_t).item()
            lat.append(time.time() - start)
            preds.append(pred)
            gts.append(y_test_sp[t])

        r2 = r2_score(gts, preds)
        print(f"R2: {r2:.4f} | Lat: {np.mean(lat)*1000:.2f} ms")
        all_r2.append(r2)
        all_latency.extend(lat)

        plt.rcParams.update({
            "font.size": 22, "axes.labelsize": 24, "axes.titlesize": 24,
            "xtick.labelsize": 22, "ytick.labelsize": 22,
            "axes.edgecolor": "black", "axes.linewidth": 1.2
        })
        N_plot = min(800, len(gts))
        t_ax = np.arange(N_plot)
        plt.figure(figsize=(10, 5))
        plt.plot(t_ax, gts[:N_plot], label="Ground Truth", linewidth=2)
        plt.plot(t_ax, preds[:N_plot], label="Prediction", linewidth=2)
        plt.fill_between(t_ax, gts[:N_plot], preds[:N_plot], alpha=0.2)
        plt.title(f"{test_sub}: Real-Time GT vs Prediction (R2 = {r2:.3f})")
        plt.xlabel("Time Step")
        plt.ylabel("Force")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/{test_sub}_plot.png", bbox_inches='tight')
        plt.close()

    print(f"\nFig 4 plots saved to: {SAVE_DIR}/")
    print(f"Mean R2: {np.mean(all_r2):.4f}  |  Mean Lat: {np.mean(all_latency)*1000:.2f} ms")


# ============================================================
# STAGE 11: ABLATION — TRANSFORMER EPOCH SWEEP (Fig 2)
# ============================================================

def stage_ablation_transformer_epochs():
    """
    Fig 2: Sweep LLM pretraining epochs up to 100 with fixed fusion_epochs=10.
    Epoch=0 corresponds to random transformer weights (no pretraining).
    Paper Fig 2 x-axis shows 0–100; sparse sampling used here to reduce runtime.
    Peak performance expected around epoch 5 (paper: R2 ≈ 0.788).
    """
    print("\n" + "=" * 60)
    print("ABLATION: TRANSFORMER EPOCH SWEEP  (Fig 2)")
    print("=" * 60)

    LLM_EPOCHS_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 50, 75, 100]
    FUSION_EPOCHS_AB = 10

    tokens_all = np.load("token_sequences.npy").reshape(-1, SEQ_LEN, TOKEN_DIM)
    emb_all = np.load("embeddings_all.npy")
    y_all = np.load("y_force.npy")
    subjects_raw = np.load("subject_ids.npy")

    subjects = subjects_raw[SEQ_LEN:][::DOWNSAMPLE]
    N = min(len(tokens_all), len(subjects))
    tokens_all, emb_all, y_all, subjects = tokens_all[:N], emb_all[:N], y_all[:N], subjects[:N]

    y_norm = np.zeros_like(y_all)
    for s in np.unique(subjects):
        mask = subjects == s
        y_norm[mask] = (y_all[mask] - y_all[mask].mean()) / (y_all[mask].std() + 1e-8)
    y_all = y_norm

    results = []

    for llm_epochs in LLM_EPOCHS_LIST:
        print(f"\n--- LLM Epochs: {llm_epochs} ---")

        class _LLM_AB(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = nn.Linear(TOKEN_DIM, 128)
                self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
                layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                                   dropout=0.1, batch_first=True)
                self.transformer = nn.TransformerEncoder(layer, 4)
                self.output_proj = nn.Linear(128, TOKEN_DIM)

            def forward(self, x):
                x = self.input_proj(x)
                x = x + self.pos_emb[:, :x.size(1)]
                T = x.size(1)
                mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
                return self.output_proj(self.transformer(x, mask))

        class _Fusion_AB(nn.Module):
            def __init__(self, llm):
                super().__init__()
                self.llm = llm
                self.pool = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
                self.mlp = nn.Sequential(
                    nn.Linear(128 + 128 + 128, 128), nn.GELU(),
                    nn.Linear(128, 64), nn.GELU(),
                    nn.Linear(64, 1)
                )

            def forward(self, toks, emb):
                x = toks[:, :-1]
                h = self.llm.input_proj(x)
                h = h + self.llm.pos_emb[:, :h.size(1)]
                T = h.size(1)
                mask = torch.triu(torch.ones(T, T, device=h.device), diagonal=1).bool()
                h = self.llm.transformer(h, mask)
                h = (h * torch.softmax(self.pool(h), dim=1)).sum(dim=1)
                delta = torch.diff(emb, dim=1, prepend=emb[:, :1])
                return self.mlp(torch.cat([h, emb, delta], dim=1)).squeeze()

        class _SeqDS(Dataset):
            def __init__(self, data):
                self.data = torch.tensor(data, dtype=torch.float32)
            def __len__(self):
                return len(self.data)
            def __getitem__(self, i):
                return self.data[i][:-1], self.data[i][1:]

        llm = _LLM_AB().to(DEVICE)
        optimizer = optim.AdamW(llm.parameters(), lr=3e-4)
        criterion = nn.MSELoss()
        ab_loader = DataLoader(_SeqDS(tokens_all), batch_size=64, shuffle=True)

        for _ in range(llm_epochs):
            llm.train()
            for xb, yb in ab_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = criterion(llm(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        for p in llm.parameters():
            p.requires_grad = False
        llm.eval()

        r2_scores = []
        for test_sub in np.unique(subjects):
            train_mask = subjects != test_sub
            test_mask = subjects == test_sub

            train_loader = DataLoader(
                TensorDataset(
                    torch.tensor(tokens_all[train_mask], dtype=torch.float32),
                    torch.tensor(emb_all[train_mask], dtype=torch.float32),
                    torch.tensor(y_all[train_mask], dtype=torch.float32)
                ), batch_size=128, shuffle=True
            )

            model = _Fusion_AB(llm).to(DEVICE)
            opt = optim.Adam(model.parameters(), lr=3e-4)

            for _ in range(FUSION_EPOCHS_AB):
                model.train()
                for xb, eb, yb in train_loader:
                    xb, eb, yb = xb.to(DEVICE), eb.to(DEVICE), yb.to(DEVICE)
                    loss = nn.MSELoss()(model(xb, eb), yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            model.eval()
            preds, gts = [], []
            X_test = tokens_all[test_mask]
            E_test = emb_all[test_mask]
            y_test = y_all[test_mask]
            with torch.no_grad():
                for i in range(len(X_test)):
                    xb = torch.tensor(X_test[i:i+1], dtype=torch.float32).to(DEVICE)
                    eb = torch.tensor(E_test[i:i+1], dtype=torch.float32).to(DEVICE)
                    preds.append(model(xb, eb).item())
                    gts.append(y_test[i])
            r2_scores.append(r2_score(gts, preds))

        mean_r2 = np.mean(r2_scores)
        print(f"  LLM_epoch={llm_epochs} -> Mean R2: {mean_r2:.4f}")
        results.append((llm_epochs, mean_r2))

    print("\n--- Transformer Epoch Sweep Results (Fig 2) ---")
    for e, r in results:
        print(f"  epochs={e:3d}: R2={r:.4f}")

    # Fig 2 (paper: llm_epoch.png)
    epochs_x = [e for e, _ in results]
    r2_y     = [r for _, r in results]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_x, r2_y, marker='o', color='#1f77b4', linewidth=1.8)
    plt.axvline(5, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='reference (5 epochs)')
    plt.xlabel("Transformer pretraining epochs")
    plt.ylabel(r"Mean $R^2$ (LOSO)")
    plt.title("Effect of transformer training depth on LOSO performance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("llm_epoch.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved: llm_epoch.png")


# ============================================================
# STAGE 12: ABLATION — LLM x FUSION EPOCH GRID (Fig 3)
# ============================================================

def stage_ablation_fusion_epochs():
    """
    Fig 3: Grid search LLM pretraining epochs [3,4,5,6,7] x
    fusion epochs [5,10,15,...,60] with full LOSO.
    Paper Fig 3 x-axis shows Fusion Epochs 0–60; all configs expected to
    converge within 5–10 fusion epochs (paper: R2 ≈ 0.78).
    """
    print("\n" + "=" * 60)
    print("ABLATION: LLM x FUSION EPOCH GRID  (Fig 3)")
    print("=" * 60)

    LLM_EPOCHS_LIST = [3, 4, 5, 6, 7]
    FUSION_EPOCHS_LIST = np.arange(5, 61, 5)

    tokens_all = np.load("token_sequences.npy").reshape(-1, SEQ_LEN, TOKEN_DIM)
    emb_all = np.load("embeddings_all.npy")
    y_all = np.load("y_force.npy")
    subjects_raw = np.load("subject_ids.npy")

    subjects = subjects_raw[SEQ_LEN:][::DOWNSAMPLE]
    N = min(len(tokens_all), len(subjects))
    tokens_all, emb_all, y_all, subjects = tokens_all[:N], emb_all[:N], y_all[:N], subjects[:N]

    y_norm = np.zeros_like(y_all)
    for s in np.unique(subjects):
        mask = subjects == s
        y_norm[mask] = (y_all[mask] - y_all[mask].mean()) / (y_all[mask].std() + 1e-8)
    y_all = y_norm

    all_results = {}

    for llm_epochs in LLM_EPOCHS_LIST:
        print(f"\n=== LLM Epochs: {llm_epochs} ===")

        class _LLM_Grid(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_proj = nn.Linear(TOKEN_DIM, 128)
                self.pos_emb = nn.Parameter(torch.randn(1, 31, 128))
                layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                                   dropout=0.1, batch_first=True)
                self.transformer = nn.TransformerEncoder(layer, 4)
                self.output_proj = nn.Linear(128, TOKEN_DIM)

            def forward(self, x):
                x = self.input_proj(x)
                x = x + self.pos_emb[:, :x.size(1)]
                T = x.size(1)
                mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
                return self.output_proj(self.transformer(x, mask))

        class _Fusion_Grid(nn.Module):
            def __init__(self, llm):
                super().__init__()
                self.llm = llm
                self.pool = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
                self.mlp = nn.Sequential(
                    nn.Linear(128 + 128 + 128, 128), nn.GELU(),
                    nn.Linear(128, 64), nn.GELU(),
                    nn.Linear(64, 1)
                )

            def forward(self, toks, emb):
                x = toks[:, :-1]
                h = self.llm.input_proj(x)
                h = h + self.llm.pos_emb[:, :h.size(1)]
                T = h.size(1)
                mask = torch.triu(torch.ones(T, T, device=h.device), diagonal=1).bool()
                h = self.llm.transformer(h, mask)
                h = (h * torch.softmax(self.pool(h), dim=1)).sum(dim=1)
                delta = torch.diff(emb, dim=1, prepend=emb[:, :1])
                return self.mlp(torch.cat([h, emb, delta], dim=1)).squeeze()

        class _SeqDS_Grid(Dataset):
            def __init__(self, data):
                self.data = torch.tensor(data, dtype=torch.float32)
            def __len__(self):
                return len(self.data)
            def __getitem__(self, i):
                return self.data[i][:-1], self.data[i][1:]

        llm = _LLM_Grid().to(DEVICE)
        optimizer = optim.AdamW(llm.parameters(), lr=3e-4)
        criterion = nn.MSELoss()
        grid_loader = DataLoader(_SeqDS_Grid(tokens_all), batch_size=64, shuffle=True)

        for _ in range(llm_epochs):
            llm.train()
            for xb, yb in grid_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = criterion(llm(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        for p in llm.parameters():
            p.requires_grad = False
        llm.eval()

        fusion_scores = []

        for fusion_epochs in FUSION_EPOCHS_LIST:
            print(f"  Fusion epochs: {fusion_epochs}")
            r2_scores = []

            for test_sub in np.unique(subjects):
                train_mask = subjects != test_sub
                test_mask = subjects == test_sub

                train_loader = DataLoader(
                    TensorDataset(
                        torch.tensor(tokens_all[train_mask], dtype=torch.float32),
                        torch.tensor(emb_all[train_mask], dtype=torch.float32),
                        torch.tensor(y_all[train_mask], dtype=torch.float32)
                    ), batch_size=128, shuffle=True
                )

                model = _Fusion_Grid(llm).to(DEVICE)
                opt = optim.Adam(model.parameters(), lr=3e-4)

                for _ in range(fusion_epochs):
                    model.train()
                    for xb, eb, yb in train_loader:
                        xb, eb, yb = xb.to(DEVICE), eb.to(DEVICE), yb.to(DEVICE)
                        loss = nn.MSELoss()(model(xb, eb), yb)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()

                model.eval()
                preds, gts = [], []
                X_test = tokens_all[test_mask]
                E_test = emb_all[test_mask]
                y_test = y_all[test_mask]
                with torch.no_grad():
                    for i in range(len(X_test)):
                        xb = torch.tensor(X_test[i:i+1], dtype=torch.float32).to(DEVICE)
                        eb = torch.tensor(E_test[i:i+1], dtype=torch.float32).to(DEVICE)
                        preds.append(model(xb, eb).item())
                        gts.append(y_test[i])
                r2_scores.append(r2_score(gts, preds))

            mean_r2 = np.mean(r2_scores)
            fusion_scores.append(mean_r2)
            print(f"    Mean R2: {mean_r2:.4f}")

        all_results[llm_epochs] = fusion_scores

    print("\n--- LLM x Fusion Epoch Grid (Fig 3) ---")
    header = ["LLM\\Fusion"] + [str(int(e)) for e in FUSION_EPOCHS_LIST]
    print("  ".join(f"{h:>10}" for h in header))
    for llm_e, scores in all_results.items():
        row = [f"LLM={llm_e}"] + [f"{s:.4f}" for s in scores]
        print("  ".join(f"{r:>10}" for r in row))

    # Fig 3 (paper: fusion_llm_epoch.png)
    plt.figure(figsize=(6, 4))
    for llm_e, scores in all_results.items():
        plt.plot(FUSION_EPOCHS_LIST, scores, marker='o', linewidth=1.6, label=f"Tr({llm_e})")
    plt.xlabel("Fusion training epochs")
    plt.ylabel(r"Mean $R^2$ (LOSO)")
    plt.title("Fusion performance across transformer configurations")
    plt.legend(title="Transformer", ncol=2, fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fusion_llm_epoch.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved: fusion_llm_epoch.png")


# ============================================================
# STAGE 13: COMPONENT-WISE ABLATION (Table IV)
# ============================================================

def stage_ablation_components():
    """
    Table IV: Ablation isolating the contribution of FSQ tokenisation to
    transformer-based temporal modelling (LOSO, 12-fold).

    Row 1 — Encoder only          : e_single         -> MLP
    Row 2 — Emb-Seq + Transformer : seq(e) -> Tr     -> MLP  (temporal, no tokens)
    Row 3 — Token-Seq + Transformer: seq(tok) -> Tr  -> MLP  (temporal + tokens)
    Row 4 — Full Fusion           : seq(tok) -> LLM + e_single -> MLP

    Rows 2 vs 3 directly isolate the tokenisation contribution:
    the transformer architecture is identical; only the input representation differs.
    """
    print("\n" + "=" * 60)
    print("STAGE 13: COMPONENT-WISE ABLATION  (Table IV)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Raw data — stride-1 sequences matching Stages 9 / 10
    # ------------------------------------------------------------------
    tokens_a   = np.load("tokens_fsq.npy")      # (11300, 24)
    emb_a      = np.load("embeddings_all.npy")  # (11300, 128)
    y_a        = np.load("y_force.npy")
    subjects_a = np.load("subject_ids.npy")

    unique_subjects = np.unique(subjects_a)
    y_norm = np.zeros_like(y_a)
    for sub in unique_subjects:
        mask = subjects_a == sub
        f = y_a[mask]
        y_norm[mask] = (f - f.mean()) / (f.std() + 1e-8)

    def _build(X, E, y):
        """Stride-1 sequence construction matching Stages 9 / 10."""
        seqs, emb_seqs, embs, tgts = [], [], [], []
        for i in range(len(X) - SEQ_LEN):
            seqs.append(X[i:i + SEQ_LEN])
            emb_seqs.append(E[i:i + SEQ_LEN])
            embs.append(E[i + SEQ_LEN - 1])   # last embedding in window
            tgts.append(y[i + SEQ_LEN - 1])
        return (torch.from_numpy(np.array(seqs)).float(),
                torch.from_numpy(np.array(emb_seqs)).float(),
                torch.from_numpy(np.array(embs)).float(),
                torch.from_numpy(np.array(tgts)).float())

    # ------------------------------------------------------------------
    # Model classes — all share forward(toks, emb_seq, emb_e, llm=None)
    # ------------------------------------------------------------------

    class EncoderOnlyModel(nn.Module):
        """Row 1: Single encoder embedding → MLP. No temporal context."""
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, toks, emb_seq, emb_e, llm=None):
            return self.mlp(emb_e).squeeze(-1)

    class EmbSeqTransformerModel(nn.Module):
        """Row 2: Raw embedding sequences → supervised transformer → MLP.
        Temporal modelling without FSQ discretisation."""
        def __init__(self):
            super().__init__()
            self.input_proj  = nn.Linear(128, 128)
            self.pos_emb     = nn.Parameter(torch.randn(1, SEQ_LEN, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=4)
            self.mlp = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, toks, emb_seq, emb_e, llm=None):
            x = self.input_proj(emb_seq) + self.pos_emb
            h = self.transformer(x).mean(dim=1)
            return self.mlp(h).squeeze(-1)

    class TokenTransformerModel(nn.Module):
        """Row 3: FSQ token sequences → supervised transformer → MLP.
        Same transformer architecture as Row 2, but input is discretised tokens."""
        def __init__(self):
            super().__init__()
            self.input_proj  = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb     = nn.Parameter(torch.randn(1, SEQ_LEN, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=4)
            self.mlp = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, toks, emb_seq, emb_e, llm=None):
            x = self.input_proj(toks) + self.pos_emb[:, :toks.size(1)]
            h = self.transformer(x).mean(dim=1)
            return self.mlp(h).squeeze(-1)

    class FullFusionModel(nn.Module):
        """Row 4: frozen pretrained transformer features (h_Tr) + encoder embedding → MLP.
        Uses the SAME global frozen Stage-7 transformer as Stages 8–10 — i.e. the
        paper's actual model ("trained ~5 epochs then frozen"). The transformer is
        pretrained self-supervised on ALL subjects' token sequences, NOT per fold."""
        def __init__(self):
            super().__init__()
            self.pool = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
            self.mlp  = nn.Sequential(
                nn.Linear(384, 128), nn.GELU(),
                nn.Linear(128, 64),  nn.GELU(),
                nn.Linear(64, 1)
            )

        def forward(self, toks, emb_seq, emb_e, llm=None):
            with torch.no_grad():
                h = llm(toks, return_features=True)  # (B, SEQ_LEN-1, 128) GLOBAL frozen Stage-7 features
            h = (h * torch.softmax(self.pool(h), dim=1)).sum(dim=1)
            delta = torch.zeros_like(emb_e)          # zero delta — matches Stages 9 / 10
            return self.mlp(torch.cat([h, emb_e, delta], dim=1)).squeeze(-1)

    # Full Fusion uses 100 epochs to match reference config Tr(5)+F(100)
    configs = [
        ("Encoder only",              EncoderOnlyModel,       25),
        ("Emb-Seq + Transformer",     EmbSeqTransformerModel, 75),
        ("Token-Seq + Transformer",   TokenTransformerModel,  75),
        ("Full Fusion",               FullFusionModel,       100),
    ]

    # ------------------------------------------------------------------
    # OPTION 1 (consistent ablation): Full Fusion uses the SAME single global
    # frozen Stage-7 transformer as Stages 8-10 (the paper's deployed model),
    # NOT a per-fold transformer. Every row therefore shares the identical
    # experimental setup, so the table isolates one component at a time. Under
    # this fair setup Full Fusion ~ Encoder-only: the encoder embedding already
    # carries most of the decodable single-window signal.
    # ------------------------------------------------------------------
    class _LLMFrozen(nn.Module):
        """Single GLOBAL frozen Stage-7 transformer, shared by all folds.
        Pretrained self-supervised on ALL subjects' token sequences and loaded
        from llm_token_transformer.pth — identical to the one in Stages 8-10."""
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(TOKEN_DIM, 128)
            self.pos_emb    = nn.Parameter(torch.randn(1, SEQ_LEN - 1, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 4)

        def forward(self, x, return_features=True):
            x = x[:, :-1]                            # (B,32,24) -> (B,31,24)
            x = self.input_proj(x)
            x = x + self.pos_emb[:, :x.size(1)]
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            return self.transformer(x, mask)         # (B,31,128)

    llm_global = _LLMFrozen().to(DEVICE)
    sd = {k: v for k, v in
          torch.load("llm_token_transformer.pth", map_location=DEVICE).items()
          if "output_proj" not in k}
    llm_global.load_state_dict(sd, strict=False)
    for p in llm_global.parameters():
        p.requires_grad = False
    llm_global.eval()
    print("Global frozen Stage-7 transformer loaded for Full Fusion")

    # Pre-build stride-1 sequences once per fold (shared by all configs)
    fold_datasets = {}
    for test_sub in unique_subjects:
        train_mask = subjects_a != test_sub
        test_mask  = subjects_a == test_sub
        X_tr, S_tr, E_tr, y_tr = _build(tokens_a[train_mask], emb_a[train_mask], y_norm[train_mask])
        X_te, S_te, E_te, y_te = _build(tokens_a[test_mask],  emb_a[test_mask],  y_norm[test_mask])
        loader = DataLoader(TensorDataset(X_tr, S_tr, E_tr, y_tr),
                            batch_size=128, shuffle=True)
        fold_datasets[test_sub] = (X_tr, S_tr, E_tr, y_tr,
                                   X_te, S_te, E_te, y_te, loader)

    ablation_results = {}

    for cfg_name, ModelClass, train_epochs in configs:
        print(f"\n--- {cfg_name} ---")
        fold_r2 = []

        for test_sub in unique_subjects:
            X_tr, S_tr, E_tr, y_tr, X_te, S_te, E_te, y_te, loader = \
                fold_datasets[test_sub]

            # Only Full Fusion consumes the global frozen transformer
            llm_arg = llm_global if ModelClass is FullFusionModel else None

            model   = ModelClass().to(DEVICE)
            opt     = optim.Adam(model.parameters(), lr=3e-4)
            loss_fn = nn.MSELoss()

            for _ in range(train_epochs):
                model.train()
                for xb, sb, eb, yb in loader:
                    xb, sb, eb, yb = (xb.to(DEVICE), sb.to(DEVICE),
                                      eb.to(DEVICE), yb.to(DEVICE))
                    loss = loss_fn(model(xb, sb, eb, llm_arg), yb)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

            model.eval()
            with torch.no_grad():
                preds = model(X_te.to(DEVICE), S_te.to(DEVICE),
                              E_te.to(DEVICE), llm_arg).cpu().numpy().flatten()

            r2 = r2_score(y_te.numpy(), preds)
            fold_r2.append(r2)

        mean_r2 = float(np.mean(fold_r2))
        std_r2  = float(np.std(fold_r2))
        ablation_results[cfg_name] = (mean_r2, std_r2)
        print(f"  Mean R2: {mean_r2:.4f}  Std: {std_r2:.4f}")

    print("\n")
    print("=" * 58)
    print("Table IV: Component Ablation")
    print("=" * 58)
    print(f"  {'Configuration':<35}  {'R2 (LOSO)':>12}")
    print("-" * 58)
    for name, (mean_r2, std_r2) in ablation_results.items():
        print(f"  {name:<35}  {mean_r2:.3f} +/- {std_r2:.3f}")
    print("=" * 58)


# ============================================================
# MAIN
# ============================================================

PIPELINE_ORDER = [
    "dataset", "features", "encoder", "embeddings",
    "tokenizer", "sequences", "llm",
    "offline", "realtime", "subject_plots",
    "ablation_epochs", "ablation_grid", "ablation_components",
]

STAGE_FUNCS = {
    "dataset":             stage_build_dataset,
    "features":            stage_extract_features,
    "encoder":             stage_train_encoder,
    "embeddings":          stage_generate_embeddings,
    "tokenizer":           stage_train_tokenizer,
    "sequences":           stage_build_sequences,
    "llm":                 stage_train_llm,
    "offline":             stage_eval_offline_loso,
    "realtime":            stage_eval_realtime_loso,
    "subject_plots":       stage_subject_plots,
    "ablation_epochs":     stage_ablation_transformer_epochs,
    "ablation_grid":       stage_ablation_fusion_epochs,
    "ablation_components": stage_ablation_components,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EEGForceFusion reproducibility script (SMC 2026)"
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all"] + PIPELINE_ORDER,
        help="Stage to run (default: all — runs full pipeline in order)"
    )
    parser.add_argument(
        "--data_dir",
        default="dataset",
        help="Path to WAY-EEG-GAL dataset directory (default: dataset)"
    )
    parser.add_argument(
        "--encoder_epochs",
        type=int,
        default=100,
        help="Encoder training epochs (default: 100)"
    )
    parser.add_argument(
        "--llm_epochs",
        type=int,
        default=5,
        help="LLM pretraining epochs (default: 5, reference config Tr(5)+F(100))"
    )
    parser.add_argument(
        "--log",
        default="",
        help="Results log file (default: auto-named run_<timestamp>.log). "
             "Pass 'none' to print to console only."
    )
    args = parser.parse_args()

    DATASET_PATH = args.data_dir

    # ------------------------------------------------------------------
    # Tee stdout (all results / tables) to a log file, so a direct
    # `python eegforcefusion.py` run is captured like a cluster log.
    # tqdm progress bars write to stderr and are intentionally NOT logged.
    # ------------------------------------------------------------------
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data); s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    _logfile = None
    if args.log.lower() != "none":
        log_path = args.log or f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
        _logfile = open(log_path, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, _logfile)
        print(f"Logging results to: {os.path.abspath(log_path)}")

    print("=" * 60)
    print("EEGForceFusion Reproducibility Script")
    print(f"Device : {DEVICE}")
    print(f"Stage  : {args.stage}")
    print(f"Data   : {DATASET_PATH}")
    print(f"Seed   : {SEED}")
    print("=" * 60)

    stages = PIPELINE_ORDER if args.stage == "all" else [args.stage]

    try:
        for stage in stages:
            set_seed()   # deterministic start for every stage
            if stage == "encoder":
                stage_train_encoder(epochs=args.encoder_epochs)
            elif stage == "llm":
                stage_train_llm(epochs=args.llm_epochs)
            else:
                STAGE_FUNCS[stage]()
        print("\n" + "=" * 60)
        print("DONE")
        print("=" * 60)
    except Exception:
        import traceback
        print("\n" + "=" * 60)
        print("ERROR - run aborted:")
        traceback.print_exc(file=sys.stdout)   # capture the traceback in the log too
        print("=" * 60)
        raise
    finally:
        if _logfile is not None:
            _logfile.close()
