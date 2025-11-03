#!/usr/bin/env python3
"""
DrainPulse (single file) — Hydraulics-from-Sound model

What this script does:
- Trains a small CNN+Transformer model to predict:
  (a) hydraulic state (0..4) from 5–10s audio, and
  (b) a log-normal time-to-overflow (TTO) distribution (handles censoring).
- Runs inference on a .wav clip to output state probs + hazard for 15/30/60/90 min.

Quick start (CPU ok; GPU faster):
1) python -m pip install -r requirements_dp.txt
2) python drainpulse_single.py train
3) python drainpulse_single.py infer --wav data/clips/sample_000.wav
"""

import os, sys, math, json, argparse, random
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd
import soundfile as sf
import librosa

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------
# Utilities
# ------------------------------

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def coral_targets(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Make CORAL targets for ordinal classification."""
    K = num_classes
    y = y.long()
    t = torch.zeros((y.size(0), K-1), device=y.device)
    for k in range(K-1):
        t[:, k] = (y > k).float()
    return t

def coral_probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Convert CORAL logits -> class probabilities [B, K]."""
    sig = torch.sigmoid(logits)
    B, K_1 = sig.shape
    probs = []
    for c in range(K_1+1):
        if c == 0:
            p = 1 - sig[:, 0]
        elif c == K_1:
            p = sig[:, -1]
        else:
            p = sig[:, c-1] - sig[:, c]
        probs.append(p.clamp(0, 1))
    return torch.stack(probs, dim=1)

def lognormal_nll(mu, log_sigma, t, censored):
    """Log-normal AFT negative log-likelihood with right-censoring."""
    sigma = torch.exp(log_sigma).clamp_min(1e-4)
    t = t.clamp_min(1e-6)
    z = (torch.log(t) - mu) / sigma
    log_pdf = -torch.log(t) - torch.log(sigma) - 0.5*math.log(2*math.pi) - 0.5*z**2
    log_sf  = torch.log(1 - 0.5 * (1 + torch.erf(z / math.sqrt(2))).clamp(1e-7, 1-1e-7))
    nll = (1 - censored) * (-log_pdf) + censored * (-log_sf)
    return nll.mean()

def hazard_from_lognormal(mu, log_sigma, horizons_min: List[float]):
    """Return P(T <= H) for each horizon H (minutes)."""
    sigma = torch.exp(log_sigma).clamp_min(1e-4)
    H = torch.tensor(horizons_min, device=mu.device, dtype=mu.dtype).view(1, -1)
    z = (torch.log(H) - mu.unsqueeze(1)) / sigma.unsqueeze(1)
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return cdf.clamp(0, 1)

# ------------------------------
# Data
# ------------------------------

@dataclass
class FeatConfig:
    sample_rate: int = 16000
    n_mels: int = 128
    win_length: int = 400      # 25 ms at 16k
    hop_length: int = 160      # 10 ms at 16k
    fmin: int = 20
    fmax: int = 4000
    clip_seconds: float = 5.0

def load_wav(path: str, target_sr: int) -> np.ndarray:
    wav, sr = sf.read(path, always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return wav.astype(np.float32)

def wav_to_logmel(wav: np.ndarray, cfg: FeatConfig) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=wav, sr=cfg.sample_rate,
        n_fft=cfg.win_length*2,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin, fmax=cfg.fmax,
        power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-6)
    return S_db.astype(np.float32)  # [n_mels, T]

def create_synth_dataset(root="data", n_clips=120, cfg: FeatConfig = FeatConfig()):
    """
    Creates a tiny synthetic dataset:
    - data/clips/sample_000.wav ... sample_119.wav
    - data/labels.csv with columns:
      clip_id,wav_path,drain_id,t_start,duration_s,state_label,episode_id,overflow_time_min,censored
    """
    os.makedirs(os.path.join(root, "clips"), exist_ok=True)
    rows = []
    def synth_wave(state, seconds=5.0):
        t = np.linspace(0, seconds, int(cfg.sample_rate*seconds), endpoint=False)
        x = np.random.randn(t.size) * 0.01
        b = np.random.randn(8); x = np.convolve(x, b, mode="same")
        if state >= 2:
            f0 = np.random.uniform(180, 300); x += 0.02*np.sin(2*np.pi*f0*t)
            if state >= 3: x += 0.015*np.sin(2*np.pi*(f0*1.5)*t + 0.3)
        if state >= 1:
            m = 1 + 0.2*np.sin(2*np.pi*np.random.uniform(2,6)*t); x = x*m
        x /= (np.max(np.abs(x))+1e-6); return (x*0.8).astype(np.float32)

    for i in range(n_clips):
        state = int(np.random.choice([0,1,2,3,4], p=[0.25,0.25,0.25,0.15,0.10]))
        wav = synth_wave(state, seconds=cfg.clip_seconds)
        path = f"clips/sample_{i:03d}.wav"
        sf.write(os.path.join(root, path), wav, cfg.sample_rate, subtype="PCM_16")

        base_tto = {0:200, 1:120, 2:60, 3:30, 4:10}[state]
        tto = float(max(1.0, np.random.lognormal(mean=np.log(base_tto), sigma=0.4)))
        censored = int(np.random.rand() > 0.7)
        if censored: tto = tto * float(np.random.uniform(0.5, 0.9))

        rows.append(dict(
            clip_id=f"sample_{i:03d}", wav_path=path, drain_id=f"drain_{i%20:02d}",
            t_start=i, duration_s=cfg.clip_seconds, state_label=state,
            episode_id=f"epi_{i//10:02d}", overflow_time_min=tto, censored=censored,
        ))
    pd.DataFrame(rows).to_csv(os.path.join(root, "labels.csv"), index=False)

class DrainDataset(torch.utils.data.Dataset):
    def __init__(self, root="data", split="train", feat_cfg: FeatConfig = FeatConfig()):
        self.root, self.cfg = root, feat_cfg
        csv = os.path.join(root, "labels.csv")
        if not os.path.exists(csv): create_synth_dataset(root=root, cfg=feat_cfg)
        df = pd.read_csv(csv); idx = np.arange(len(df)); train_mask = (idx % 5) != 0
        self.df = df[train_mask] if split == "train" else df[~train_mask]; self.df = self.df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav = load_wav(os.path.join(self.root, row["wav_path"]), self.cfg.sample_rate)
        S = wav_to_logmel(wav, self.cfg); S = torch.from_numpy(S).unsqueeze(0)
        y_state = torch.tensor(int(row["state_label"]), dtype=torch.long)
        tto = torch.tensor(float(max(row["overflow_time_min"], 1e-3)), dtype=torch.float32)
        cens = torch.tensor(int(row["censored"]), dtype=torch.float32)
        return {"spec": S, "state": y_state, "tto": tto, "censored": cens}

# ------------------------------
# Model
# ------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1, pool=2, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d((1, pool))
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        x = self.conv(x); x = F.relu(self.bn(x)); x = self.pool(x); x = self.drop(x); return x

class TinyTransformer(nn.Module):
    def __init__(self, d_model, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
    def forward(self, x): return self.enc(x)

class DrainPulseNet(nn.Module):
    def __init__(self, n_mels=128, cnn_channels=[32,64,128], emb_dim=128, num_classes=5, transformer_layers=2, dropout=0.1):
        super().__init__()
        C = cnn_channels
        self.block1 = ConvBlock(1, C[0], pool=2, dropout=dropout)
        self.block2 = ConvBlock(C[0], C[1], pool=2, dropout=dropout)
        self.block3 = ConvBlock(C[1], C[2], pool=2, dropout=dropout)
        self.proj = nn.Linear(C[-1]*n_mels, emb_dim)
        self.trans = TinyTransformer(d_model=emb_dim, nhead=4, num_layers=transformer_layers, dropout=dropout)
        self.ordinal_head = nn.Linear(emb_dim, num_classes-1)
        self.surv_head = nn.Linear(emb_dim, 2)
    def forward(self, spec):
        x = self.block1(spec); x = self.block2(x); x = self.block3(x)
        B,C,F,T = x.shape
        x = x.permute(0,3,1,2).contiguous().view(B, T, C*F)
        x = self.proj(x); x = self.trans(x); x = x.mean(dim=1)
        ord_logits = self.ordinal_head(x)
        mu, log_sigma = self.surv_head(x).chunk(2, dim=-1)
        return {"ord_logits": ord_logits, "mu": mu.squeeze(-1), "log_sigma": log_sigma.squeeze(-1)}

# ------------------------------
# Train / Infer
# ------------------------------

def train(root="data"):
    set_seed(42)
    feat_cfg = FeatConfig()
    ds_tr = DrainDataset(root=root, split="train", feat_cfg=feat_cfg)
    ds_va = DrainDataset(root=root, split="val", feat_cfg=feat_cfg)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=16, shuffle=True, num_workers=0)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=16, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrainPulseNet(n_mels=feat_cfg.n_mels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    best = 1e9
    for epoch in range(1, 6):
        model.train(); tr=0; n=0
        for batch in dl_tr:
            spec = batch["spec"].to(device); state = batch["state"].to(device)
            tto = batch["tto"].to(device); cens = batch["censored"].to(device)
            out = model(spec)
            ord_loss = F.binary_cross_entropy_with_logits(out["ord_logits"], coral_targets(state, 5))
            surv_loss = lognormal_nll(out["mu"], out["log_sigma"], tto, cens)
            loss = ord_loss + surv_loss
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tr += float(loss.item()) * spec.size(0); n += spec.size(0)
        with torch.no_grad():
            v=0; vn=0; model.eval()
            for batch in dl_va:
                spec = batch["spec"].to(device); state = batch["state"].to(device)
                tto = batch["tto"].to(device); cens = batch["censored"].to(device)
                out = model(spec)
                ord_loss = F.binary_cross_entropy_with_logits(out["ord_logits"], coral_targets(state, 5))
                surv_loss = lognormal_nll(out["mu"], out["log_sigma"], tto, cens)
                v += float((ord_loss+surv_loss).item()) * spec.size(0); vn += spec.size(0)
        vavg = v/max(1,vn)
        print(f"epoch {epoch} train_loss={tr/max(1,n):.4f} val_loss={vavg:.4f}")
        if vavg < best:
            best = vavg
            torch.save({"state_dict": model.state_dict(), "feat_cfg": feat_cfg.__dict__, "meta":{"epoch":epoch,"val_loss":best}}, "drainpulse_ckpt.pt")
            print("✓ saved drainpulse_ckpt.pt")

def infer(wav_path: str, ckpt: str = "drainpulse_ckpt.pt", horizons=(15,30,60,90)):
    if not os.path.exists(ckpt): raise SystemExit("Checkpoint not found. Run: python drainpulse_single.py train")
    ck = torch.load(ckpt, map_location="cpu")
    feat_cfg = FeatConfig(**ck.get("feat_cfg", {}))
    model = DrainPulseNet(n_mels=feat_cfg.n_mels); model.load_state_dict(ck["state_dict"], strict=False); model.eval()

    wav = load_wav(wav_path, feat_cfg.sample_rate)
    S = wav_to_logmel(wav, feat_cfg); S = torch.from_numpy(S).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        out = model(S)
        # move tensors off-graph and flatten hazards
        state_probs = coral_probs_from_logits(out["ord_logits"]).squeeze(0).detach().cpu()     # [K]
        hazards = hazard_from_lognormal(
            out["mu"].unsqueeze(0),
            out["log_sigma"].unsqueeze(0),
            list(horizons)
        ).detach().cpu().reshape(-1)  # -> [len(H)]

    classes = ["clear","accelerating","vortex","partial_clog","choke"]
    pred_idx = int(torch.argmax(state_probs).item())

    print(json.dumps({
        "predicted_state": classes[pred_idx],
        "state_probs": {c: float(state_probs[i].item()) for i, c in enumerate(classes)},
        "hazard": {f"{H}m": float(hazards[i].item()) for i, H in enumerate(horizons)}
    }, indent=2))

# ------------------------------
# CLI
# ------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train"); p_train.add_argument("--data_root", default="data")
    p_inf = sub.add_parser("infer");  p_inf.add_argument("--wav", required=True); p_inf.add_argument("--ckpt", default="drainpulse_ckpt.pt"); p_inf.add_argument("--horizons", default="15,30,60,90")
    args = p.parse_args(); set_seed(42)
    if args.cmd == "train":
        os.makedirs(args.data_root, exist_ok=True)
        if not os.path.exists(os.path.join(args.data_root, "labels.csv")):
            print("No dataset found — creating a tiny synthetic dataset...")
            create_synth_dataset(root=args.data_root)
        train(root=args.data_root)
    else:
        horizons = tuple(int(x) for x in str(args.horizons).split(","))
        infer(args.wav, ckpt=args.ckpt, horizons=horizons)