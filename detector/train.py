#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train ONLY CM3 (WavLM -> temporal CNN -> pooling -> classifier) for ASVspoof5 Track 1.

- WavLM is frozen (default) and used as frame-level feature extractor.
- CM3 is trained with BCE on spoof vs bonafide (single-logit) OR 2-class CE (optional).
  This script uses 2-class logits by default (better for pytorch-grad-cam ClassifierOutputTarget).

- Fast train-time eval: pooled + per-attack EER on stratified subsets (train/dev).
- Final full evaluation: pooled + per-attack EER on full dev + full eval once at end.
- Optional final-eval-only mode from an existing checkpoint.
- Saves best + last checkpoints.

Requirements:
  pip install torch torchaudio transformers numpy tqdm
"""

import os
# os.environ['HF_HOME'] = '/tmp/hf_cache'
import csv
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import torchaudio
from tqdm import tqdm


# =========================
# CONFIG
# =========================

# Set ASVSPOOF5_ROOT to the folder containing flac_T/, flac_D/, flac_E/ and ASVspoof5_protocols/
ASVSPOOF5_ROOT     = os.environ.get("ASVSPOOF5_ROOT", "./data/ASVspoof5")
PROTOCOL_DIR       = os.path.join(ASVSPOOF5_ROOT, "ASVspoof5_protocols")

TRAIN_PROTOCOL_TSV = os.path.join(PROTOCOL_DIR, "ASVspoof5.train.tsv")
TRAIN_AUDIO_ROOT   = os.path.join(ASVSPOOF5_ROOT, "flac_T")

DEV_PROTOCOL_TSV   = os.path.join(PROTOCOL_DIR, "ASVspoof5.dev.track_1.tsv")
DEV_AUDIO_ROOT     = os.path.join(ASVSPOOF5_ROOT, "flac_D")

EVAL_PROTOCOL_TSV  = os.path.join(PROTOCOL_DIR, "ASVspoof5.eval.track_1.tsv")
EVAL_AUDIO_ROOT    = os.path.join(ASVSPOOF5_ROOT, "flac_E")

SAMPLE_RATE = 16000
MAX_SECONDS = 5.0

# random temporal cropping of long audio - if disabled, uses first 5s
TRAIN_RANDOM_CROP = True
EVAL_RANDOM_CROP  = False

EVAL_FRACTION = 0.10

# HF model id or a local snapshot path (paper: revision 4c66d4806a428f2e922ccfa1a962776e232d487b)
WAVLM_NAME = os.environ.get("WAVLM_NAME", "microsoft/wavlm-base-plus")

WAVLM_LAYER = -1
FREEZE_WAVLM = True

# CM3
CM_CHANNELS = 256
CM_KERNEL   = 5
DROPOUT     = 0.2
NUM_CLASSES = 2  # 2-class logits: [bonafide, spoof]

# Experimental flags (toggle individual changes)
USE_RESIDUALS = False        # Add residual connections + multiple conv layers
USE_LR_SCHEDULER = True      # Use cosine annealing with warmup
LAYER_CONCAT = False         # Concatenate layers 7 + 11 instead of just layer -1
INCREASE_CAPACITY = True     # Use CM_CHANNELS=512 instead of 256

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 48  # per GPU; the paper model was trained on 2 GPUs with torchrun
NUM_WORKERS = 4
USE_DDP = True  # used only when launched with torchrun; plain python runs on one GPU
EPOCHS = 200  # 50 originally, 10 for testing, 200 for full 
LR = 3e-4
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 5.0
USE_AMP = True

# checkpoints are written to <SAVE_DIR>/<config name>, i.e. ./checkpoints/scheduler_cap512 for the paper config
SAVE_DIR = os.environ.get("CKPT_DIR", "./checkpoints")
SEED = 1234

# skip training and just run final eval from checkpoint
FINAL_EVAL_ONLY = False
FINAL_EVAL_CKPT = ""  


# =========================
# Config Summary
# =========================

def get_config_name() -> str:
    """Build experiment name from active flags."""
    parts = []
    if USE_RESIDUALS:
        parts.append("residuals")
    if USE_LR_SCHEDULER:
        parts.append("scheduler")
    if LAYER_CONCAT:
        parts.append("layer7+11")
    elif WAVLM_LAYER != -1:
        parts.append(f"layer{WAVLM_LAYER}")
    if INCREASE_CAPACITY:
        parts.append("cap512")
    return "_".join(parts) if parts else "baseline"


# =========================
# Repro
# =========================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def can_use_distributed() -> bool:
    """Require torchrun-style env vars before initializing torch.distributed."""
    required_env = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    return USE_DDP and torch.cuda.is_available() and all(name in os.environ for name in required_env)

seed_everything(SEED)


# =========================
# Protocol
# =========================

@dataclass
class ProtocolRow:
    speaker_id: str
    file_id: str
    key: str
    attack_label: str

def normalize_key(key: str) -> str:
    k = (key or "").strip().lower()
    if k in ("bonafide", "bona_fide", "genuine", "human", "target"):
        return "bonafide"
    if k in ("spoof", "fake", "attack", "nontarget", "non-target", "impostor"):
        return "spoof"
    return "spoof" if "spoof" in k else "bonafide"

def read_protocol(path: str) -> List[ProtocolRow]:
    rows: List[ProtocolRow] = []
    with open(path, "r", encoding="utf-8") as f:
        first = None
        for line in f:
            line = line.strip()
            if line:
                first = line
                break
        if first is None:
            raise RuntimeError(f"Empty protocol file: {path}")
        is_header = ("\t" in first) and any(c.isalpha() for c in first.split("\t"))

    if is_header:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            cols = reader.fieldnames or []

            def pick(*names):
                for n in names:
                    if n in cols:
                        return n
                return None

            c_file = pick("file_id", "utt_id", "trial_id", "filename", "file")
            c_spk  = pick("speaker_id", "spk_id", "speaker", "spk")
            c_key  = pick("key", "label", "bonafide_spoof", "class", "target")
            c_att  = pick("attack_label", "attack", "system_id", "sys_id", "codec", "attack_type")

            if c_file is None or c_key is None:
                raise RuntimeError(f"Could not find columns in TSV. Found: {cols}")

            for r in reader:
                file_id = (r.get(c_file) or "").strip()
                if not file_id:
                    continue
                speaker_id = (r.get(c_spk) or "NA").strip() if c_spk else "NA"
                key = normalize_key((r.get(c_key) or "").strip())
                attack_label = (r.get(c_att) or "-").strip() if c_att else "-"
                rows.append(ProtocolRow(file_id=file_id, speaker_id=speaker_id, key=key, attack_label=attack_label))
        return rows

    # whitespace fallback
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            speaker_id = parts[0]
            file_id = parts[1]
            key = None
            for p in parts[::-1]:
                pl = p.lower()
                if pl in ("spoof", "bonafide", "bona_fide"):
                    key = pl
                    break
            if key is None:
                continue
            attack_label = "-"
            key_pos = len(parts) - 1 - parts[::-1].index(key)
            if key_pos - 1 >= 0:
                cand = parts[key_pos - 1]
                if cand not in ("-", "spoof", "bonafide", "bona_fide"):
                    attack_label = cand
            rows.append(ProtocolRow(file_id=file_id, speaker_id=speaker_id, key=normalize_key(key), attack_label=attack_label))
    if not rows:
        raise RuntimeError(f"No rows parsed from {path}.")
    return rows


# =========================
# Stratified eval subset
# =========================

def build_eval_subset_rows(rows: List[ProtocolRow], fraction: float, seed: int) -> List[ProtocolRow]:
    rng = random.Random(seed)
    bonafide = [r for r in rows if r.key == "bonafide"]
    spoof_by_attack: Dict[str, List[ProtocolRow]] = {}
    for r in rows:
        if r.key != "spoof":
            continue
        spoof_by_attack.setdefault((r.attack_label or "-").strip(), []).append(r)

    bf_pool = bonafide[:]
    rng.shuffle(bf_pool)

    subset: List[ProtocolRow] = []
    for a in sorted(spoof_by_attack.keys()):
        srows = spoof_by_attack[a]
        n_take = max(1, int(math.ceil(fraction * len(srows))))
        s_sel = srows[:] if n_take >= len(srows) else rng.sample(srows, n_take)
        subset.extend(s_sel)

        # match bonafide count
        if len(bf_pool) >= n_take:
            subset.extend(bf_pool[:n_take])
            bf_pool = bf_pool[n_take:]
        else:
            # sample with replacement if needed
            subset.extend(bf_pool)
            bf_pool = []
            remaining = n_take - (len(subset) - len(s_sel))  # crude, safe
            subset.extend([rng.choice(bonafide) for _ in range(max(0, remaining))])

    rng.shuffle(subset)
    n_bf = sum(1 for r in subset if r.key == "bonafide")
    n_sp = sum(1 for r in subset if r.key == "spoof")
    print(f"[EvalSubset] fraction={fraction:.2f} | subset size={len(subset)} (bf={n_bf}, spoof={n_sp}) | attacks={len(spoof_by_attack)}")
    return subset


# =========================
# Dataset
# =========================

class ASVspoof5Dataset(Dataset):
    def __init__(self, rows: List[ProtocolRow], audio_root: str, random_crop: bool):
        self.rows = rows
        self.audio_root = audio_root
        self.random_crop = bool(random_crop)
        self.max_samples = int(MAX_SECONDS * SAMPLE_RATE) if MAX_SECONDS else None

    def _path(self, file_id: str) -> str:
        return os.path.join(self.audio_root, f"{file_id}.flac")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        wav, sr = torchaudio.load(self._path(r.file_id))
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        wav = wav.mean(dim=0)

        if self.max_samples is not None and wav.numel() > self.max_samples:
            if self.random_crop:
                start = int(torch.randint(0, wav.numel() - self.max_samples + 1, (1,)).item())
                wav = wav[start:start + self.max_samples]
            else:
                wav = wav[:self.max_samples]

        return {
            "wav": wav,
            "length": wav.numel(),
            "file_id": r.file_id,
            "key": r.key,
            "attack_label": r.attack_label
        }

def collate_pad(batch: List[dict]) -> dict:
    wavs = [b["wav"] for b in batch]
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    wavs = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    return {
        "wavs": wavs,
        "lengths": lengths,
        "file_id": [b["file_id"] for b in batch],
        "key": [b["key"] for b in batch],
        "attack_label": [b["attack_label"] for b in batch],
    }


# =========================
# WavLM front-end
# =========================

class WavLMFrontEnd(nn.Module):
    def __init__(self, model_name: str, layer: int, device: torch.device, freeze: bool = True, concat_layers: bool = False):
        super().__init__()
        from transformers import AutoModel
        self.device = device
        self.layer = layer
        self.concat_layers = concat_layers  # Concat layers 7 + 11
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True, use_safetensors=True).to(device)
        self.model.eval()
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, wavs: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        wavs = wavs.to(self.device).float()
        lengths = lengths.to(self.device).long()

        B, Nmax = wavs.shape
        t = torch.arange(Nmax, device=self.device).unsqueeze(0)
        attention_mask = (t < lengths.unsqueeze(1)).long()

        # per-utt normalization (valid part)
        out_list = []
        for b in range(B):
            L = int(lengths[b].item())
            x = wavs[b, :L]
            x = (x - x.mean()) / (x.std(unbiased=False) + 1e-5)
            xb = torch.zeros_like(wavs[b])
            xb[:L] = x
            out_list.append(xb)
        wavs = torch.stack(out_list, dim=0)

        out = self.model(input_values=wavs, attention_mask=attention_mask, output_hidden_states=True)

        if self.concat_layers:
            h_mid = out.hidden_states[7]   # Middle layer
            h_last = out.hidden_states[-1] # Last layer
            h = torch.cat([h_mid, h_last], dim=-1)  # (B,T,2*D)
        else:
            h = out.hidden_states[self.layer]  # (B,T,D)

        T = h.size(1)
        ratio = T / max(int(Nmax), 1)
        valid_T = torch.clamp((lengths.float() * ratio).long(), min=1, max=T)
        tt = torch.arange(T, device=self.device).unsqueeze(0)
        pad_mask = (tt >= valid_T.unsqueeze(1))
        return h, pad_mask


# =========================
# CM3
# =========================

class CM3(nn.Module):
    """
    Temporal CNN over WavLM frames, 2-class logits [bonafide, spoof].
    Target Grad-CAM layer: self.conv1 (or self.conv for simple version)
    """
    def __init__(self, d_in: int, channels: int, k: int, dropout: float, num_classes: int, use_residuals: bool = False):
        super().__init__()
        self.use_residuals = use_residuals
        self.in_proj = nn.Linear(d_in, channels)

        if use_residuals:
            # Multiple conv blocks with residual connections
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=k, padding=k // 2)
            self.bn1 = nn.BatchNorm1d(channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=k, padding=k // 2)
            self.bn2 = nn.BatchNorm1d(channels)
            self.conv3 = nn.Conv1d(channels, channels, kernel_size=k, padding=k // 2)
            self.bn3 = nn.BatchNorm1d(channels)
            self.act = nn.GELU()
            head_in = channels
        else:
            # ORIGINAL simple single conv
            self.conv = nn.Conv1d(channels, channels, kernel_size=k, padding=k // 2)
            self.act = nn.GELU()
            head_in = channels

        # Classification head (larger if using residuals)
        head_layers = [nn.LayerNorm(head_in)]
        hidden_dim = 512 if use_residuals else 256
        head_layers.append(nn.Linear(head_in, hidden_dim))
        head_layers.append(nn.GELU())
        head_layers.append(nn.Dropout(dropout))
        head_layers.append(nn.Linear(hidden_dim, num_classes))

        self.head = nn.Sequential(*head_layers)

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # h: (B,T,D)
        x = self.in_proj(h)              # (B,T,C)
        x = x.transpose(1, 2)            # (B,C,T)

        if self.use_residuals:
            # Conv block 1 with residual
            res = x
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.act(x)
            x = x + res

            # Conv block 2
            res = x
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.act(x)
            x = x + res

            # Conv block 3
            res = x
            x = self.conv3(x)
            x = self.bn3(x)
            x = self.act(x)
            x = x + res
        else:
            # Simple conv
            x = self.conv(x)
            x = self.act(x)

        x = x.transpose(1, 2)            # (B,T,C)

        valid = (~pad_mask).unsqueeze(-1).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        pooled = (x * valid).sum(dim=1) / denom  # (B,C)
        logits = self.head(pooled)               # (B,2)
        return logits


# =========================
# EER
# =========================

def compute_eer_from_scores(labels: List[int], scores: List[float]) -> float:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)
    idx = np.argsort(scores)[::-1]
    labels = labels[idx]
    P = np.sum(labels == 1)
    N = np.sum(labels == 0)
    if P == 0 or N == 0:
        return float("nan")
    tp = np.cumsum(labels == 1)
    fp = np.cumsum(labels == 0)
    fn = P - tp
    fpr = fp / max(N, 1)
    fnr = fn / max(P, 1)
    j = np.argmin(np.abs(fpr - fnr))
    return float(0.5 * (fpr[j] + fnr[j]))

def pooled_and_per_attack_eer(labels: List[int], scores: List[float], attacks: List[str]) -> Tuple[float, Dict[str, float]]:
    pooled = compute_eer_from_scores(labels, scores)

    bf_idx = [i for i, y in enumerate(labels) if y == 0]
    bf_labels = [labels[i] for i in bf_idx]
    bf_scores = [scores[i] for i in bf_idx]

    per_attack: Dict[str, float] = {}
    attack_set = sorted(set([a for a, y in zip(attacks, labels) if y == 1]))
    for a in attack_set:
        sp_idx = [i for i, (att, y) in enumerate(zip(attacks, labels)) if y == 1 and att == a]
        if not sp_idx:
            continue
        a_labels = bf_labels + [labels[i] for i in sp_idx]
        a_scores = bf_scores + [scores[i] for i in sp_idx]
        per_attack[a] = compute_eer_from_scores(a_labels, a_scores)
    return pooled, per_attack


@torch.no_grad()
def evaluate(loader: DataLoader, wavlm: WavLMFrontEnd, model: CM3, device: torch.device, desc: str):
    model.eval()
    all_scores = []
    all_labels = []
    all_attacks = []

    for batch in tqdm(loader, desc=desc, dynamic_ncols=True, leave=False):
        wavs = batch["wavs"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)

        # label: bonafide=0, spoof=1
        y = [1 if k.lower() == "spoof" else 0 for k in batch["key"]]

        h, pad_mask = wavlm(wavs, lengths)
        logits = model(h, pad_mask)  # (B,2)
        # score for EER: use spoof logit (class 1)
        score = logits[:, 1].detach().cpu().numpy().tolist()

        all_scores.extend(score)
        all_labels.extend(y)
        all_attacks.extend(batch["attack_label"])

    return pooled_and_per_attack_eer(all_labels, all_scores, all_attacks)


# =========================
# Main
# =========================

def main():
    # Initialize distributed training
    rank = 0
    world_size = 1
    if can_use_distributed():
        dist.init_process_group(backend="nccl")

        rank = dist.get_rank()
        world_size = dist.get_world_size()

        local_rank = int(os.environ["LOCAL_RANK"])

        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(DEVICE)
    
    if rank == 0:
        print(f"[Device] {device} | AMP={USE_AMP} | DDP rank={rank}/{world_size}")

    # Create experiment-specific save dir
    config_name = get_config_name()
    exp_save_dir = os.path.join(SAVE_DIR, config_name) if config_name != "baseline" else SAVE_DIR
    os.makedirs(exp_save_dir, exist_ok=True)

    if rank == 0:
        print(f"[Config] {config_name}")
        print(f"[Flags] residuals={USE_RESIDUALS} scheduler={USE_LR_SCHEDULER} layer_concat={LAYER_CONCAT} capacity={INCREASE_CAPACITY}")

    dev_rows   = read_protocol(DEV_PROTOCOL_TSV)
    eval_rows  = read_protocol(EVAL_PROTOCOL_TSV)

    train_loader = None
    train_eval_loader = None
    dev_eval_loader = None

    if not FINAL_EVAL_ONLY:
        train_rows = read_protocol(TRAIN_PROTOCOL_TSV)
        if rank == 0:
            print(f"[Protocol] train={len(train_rows)} dev={len(dev_rows)} eval={len(eval_rows)}")

        train_eval_rows = build_eval_subset_rows(train_rows, EVAL_FRACTION, SEED + 10)
        dev_eval_rows   = build_eval_subset_rows(dev_rows, EVAL_FRACTION, SEED + 20)

        train_ds = ASVspoof5Dataset(train_rows, TRAIN_AUDIO_ROOT, random_crop=TRAIN_RANDOM_CROP)
        train_eval_ds = ASVspoof5Dataset(train_eval_rows, TRAIN_AUDIO_ROOT, random_crop=EVAL_RANDOM_CROP)
        dev_eval_ds = ASVspoof5Dataset(dev_eval_rows, DEV_AUDIO_ROOT, random_crop=EVAL_RANDOM_CROP)

        # Use DistributedSampler for training
        if USE_DDP and world_size > 1:
            train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED)
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler,
                                      num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, collate_fn=collate_pad)
        else:
            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                      num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, collate_fn=collate_pad)
        train_eval_loader = DataLoader(train_eval_ds, batch_size=BATCH_SIZE, shuffle=False,
                                       num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=collate_pad)
        dev_eval_loader = DataLoader(dev_eval_ds, batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=collate_pad)
    else:
        if rank == 0:
            print(f"[Protocol] dev={len(dev_rows)} eval={len(eval_rows)} | FINAL_EVAL_ONLY=True")

    full_dev_rows   = dev_rows
    full_eval_rows  = eval_rows

    full_dev_ds = ASVspoof5Dataset(full_dev_rows, DEV_AUDIO_ROOT, random_crop=EVAL_RANDOM_CROP)
    full_eval_ds = ASVspoof5Dataset(full_eval_rows, EVAL_AUDIO_ROOT, random_crop=EVAL_RANDOM_CROP)
    full_dev_loader = DataLoader(full_dev_ds, batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=collate_pad)
    full_eval_loader = DataLoader(full_eval_ds, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=collate_pad)

    # Adjust capacity if needed
    effective_channels = 512 if INCREASE_CAPACITY else CM_CHANNELS

    # WavLM
    wavlm = WavLMFrontEnd(WAVLM_NAME, WAVLM_LAYER, device, freeze=FREEZE_WAVLM, concat_layers=LAYER_CONCAT)
    wavlm.eval()

    # infer embedding dim D
    with torch.no_grad():
        dummy = torch.zeros(1, int(MAX_SECONDS * SAMPLE_RATE), device=device)
        dummy_len = torch.tensor([dummy.size(1)], device=device)
        h, _ = wavlm(dummy, dummy_len)
        D = h.size(-1)
    layer_mode = "concat(7+11)" if LAYER_CONCAT else f"layer={WAVLM_LAYER}"
    print(f"[WavLM] {WAVLM_NAME} {layer_mode} -> D={D}")

    model = CM3(D, effective_channels, CM_KERNEL, DROPOUT, NUM_CLASSES, use_residuals=USE_RESIDUALS).to(device)
    
    # Wrap with DDP if enabled
    if USE_DDP and world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], output_device=device.index)
        model_module = model.module  # for checkpoint saves
    else:
        model_module = model

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    # Optional learning rate scheduler
    scheduler = None
    if USE_LR_SCHEDULER and train_loader is not None:
        # Warmup + cosine annealing
        def lr_lambda(current_step):
            warmup_steps = 2000
            total_steps = EPOCHS * len(train_loader)
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * (current_step - warmup_steps) / (total_steps - warmup_steps))))

        from torch.optim.lr_scheduler import LambdaLR
        scheduler = LambdaLR(opt, lr_lambda)
        if rank == 0:
            print(f"[LR Scheduler] Warmup=2000 steps, cosine annealing enabled")

    best_dev = float("inf")
    path_best = os.path.join(exp_save_dir, "CM3_best.pt")
    path_last = os.path.join(exp_save_dir, "CM3_last.pt")

    if not FINAL_EVAL_ONLY:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            running = 0.0
            nb = 0

            pbar = tqdm(train_loader, desc=f"CM3 Epoch {epoch}/{EPOCHS}", dynamic_ncols=True)
            for batch in pbar:
                wavs = batch["wavs"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)

                # 2-class target: bonafide=0, spoof=1
                y = torch.tensor([1 if k.lower() == "spoof" else 0 for k in batch["key"]],
                                 device=device, dtype=torch.long)

                with torch.no_grad():
                    h, pad_mask = wavlm(wavs, lengths)

                opt.zero_grad(set_to_none=True)

                if scaler.is_enabled():
                    with torch.cuda.amp.autocast():
                        logits = model(h, pad_mask)                 # (B,2)
                        loss = F.cross_entropy(logits, y)           # CE
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    scaler.step(opt)
                    scaler.update()
                else:
                    logits = model(h, pad_mask)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    opt.step()

                if scheduler is not None:
                    scheduler.step()

                running += float(loss.item())
                nb += 1
                pbar.set_postfix(loss=f"{running/max(1,nb):.4f}")

            # Fast train-time monitoring on subsets
            tr_pooled, _ = evaluate(train_eval_loader, wavlm, model, device, "TrainEval(10%)")
            dv_pooled, dv_att = evaluate(dev_eval_loader, wavlm, model, device, "DevEval(10%)")

            print(
                f"\n[epoch {epoch}] Train pooled EER: {tr_pooled*100:.2f}% | "
                f"Dev pooled EER: {dv_pooled*100:.2f}%"
            )

            # Save ckpt
            ckpt = {
                "epoch": epoch,
                "cm_state": model_module.state_dict(),
                "opt_state": opt.state_dict(),
                "dev_pooled_eer": dv_pooled,
                "wavlm": {"name": WAVLM_NAME, "layer": WAVLM_LAYER, "freeze": FREEZE_WAVLM},
                "config": {
                    "MAX_SECONDS": MAX_SECONDS,
                    "BATCH_SIZE": BATCH_SIZE,
                    "LR": LR,
                    "WEIGHT_DECAY": WEIGHT_DECAY,
                    "CM_CHANNELS": CM_CHANNELS,
                    "CM_KERNEL": CM_KERNEL,
                }
            }
            if rank == 0:
                torch.save(ckpt, path_last)
                print(f"  Saved LAST: {path_last}")

                if dv_pooled < best_dev:
                    best_dev = dv_pooled
                    torch.save(ckpt, path_best)
                    # also keep every new best under its own name, so it is never overwritten
                    torch.save(ckpt, os.path.join(exp_save_dir, f"CM3_best_epoch{epoch:03d}.pt"))
                    print(f"  Saved BEST: {path_best} (dev pooled EER={best_dev*100:.2f}%)")
            
            # Sync across ranks
            if USE_DDP and world_size > 1:
                dist.barrier()

    # Final one-shot full-set evaluation
    eval_ckpt_path = FINAL_EVAL_CKPT.strip() if FINAL_EVAL_CKPT else ""
    if not eval_ckpt_path:
        eval_ckpt_path = path_best if os.path.exists(path_best) else path_last
    if not os.path.exists(eval_ckpt_path):
        raise RuntimeError(
            f"No checkpoint found for final evaluation. Checked: {eval_ckpt_path}. "
            "Train first or set FINAL_EVAL_CKPT to an existing checkpoint path."
        )

    eval_ckpt = torch.load(eval_ckpt_path, map_location=device)
    model_module.load_state_dict(eval_ckpt["cm_state"], strict=True)

    full_dv_pooled, full_dv_att = evaluate(full_dev_loader, wavlm, model, device, "DevEval(full-final)")
    full_ev_pooled, full_ev_att = evaluate(full_eval_loader, wavlm, model, device, "Eval(full-final)")

    if rank == 0:
        print(
            f"\n[Final full-set EER] Dev pooled: {full_dv_pooled*100:.2f}% | "
            f"Eval pooled: {full_ev_pooled*100:.2f}% | ckpt={eval_ckpt_path}"
        )

        final_report = os.path.join(exp_save_dir, "final_full_eval_metrics.txt")
        with open(final_report, "w", encoding="utf-8") as f:
            f.write(f"checkpoint\t{eval_ckpt_path}\n")
            f.write(f"dev_pooled_eer\t{full_dv_pooled:.8f}\n")
            f.write(f"eval_pooled_eer\t{full_ev_pooled:.8f}\n")
            f.write("\n[dev_per_attack_eer]\n")
            for k in sorted(full_dv_att.keys()):
                f.write(f"{k}\t{full_dv_att[k]:.8f}\n")
            f.write("\n[eval_per_attack_eer]\n")
            for k in sorted(full_ev_att.keys()):
                f.write(f"{k}\t{full_ev_att[k]:.8f}\n")
        print(f"Saved final full-set metrics: {final_report}")

        print("\nDone.")
    
    if USE_DDP and world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
