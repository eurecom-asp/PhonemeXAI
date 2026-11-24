#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate ONLY CM3 (WavLM -> temporal CNN -> pooling -> classifier) for ASVspoof5.

- WavLM is frozen and used as frame-level feature extractor.
- CM3 is loaded from the best checkpoint by default.
- Final evaluation reports pooled + per-attack EER on the full eval set.

Requirements:
  pip install torch torchaudio transformers numpy tqdm
"""

import os
import csv
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader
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
CM_CHANNELS = 512       # originally 256 now 512
CM_KERNEL   = 5
DROPOUT     = 0.2
NUM_CLASSES = 2  # 2-class logits: [bonafide, spoof]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 48
NUM_WORKERS = 4
SAVE_DIR = os.path.join(os.environ.get("CKPT_DIR", "./checkpoints"), "scheduler_cap512")
SEED = 1234

# evaluate this checkpoint if set; otherwise use best then last in SAVE_DIR
FINAL_EVAL_CKPT = os.environ.get("CM_CKPT", os.path.join(SAVE_DIR, "CM3_best.pt"))


# =========================
# Config Summary
# =========================

def get_config_name() -> str:
    """Build experiment name from active flags."""
    return "baseline"


# =========================
# Repro
# =========================

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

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
    def __init__(self, model_name: str, layer: int, device: torch.device, freeze: bool = True):
        super().__init__()
        from transformers import AutoModel
        self.device = device
        self.layer = layer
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
    Target Grad-CAM layer: self.conv
    """
    def __init__(self, d_in: int, channels: int, k: int, dropout: float, num_classes: int):
        super().__init__()
        self.in_proj = nn.Linear(d_in, channels)
        self.conv = nn.Conv1d(channels, channels, kernel_size=k, padding=k // 2)
        self.act = nn.GELU()
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # h: (B,T,D)
        x = self.in_proj(h)          # (B,T,C)
        x = x.transpose(1, 2)        # (B,C,T)
        x = self.conv(x)             # (B,C,T)
        x = self.act(x)
        x = x.transpose(1, 2)        # (B,T,C)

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


def resolve_checkpoint() -> str:
    best_path = os.path.join(SAVE_DIR, "CM3_best.pt")
    last_path = os.path.join(SAVE_DIR, "CM3_last.pt")
    if FINAL_EVAL_CKPT:
        return FINAL_EVAL_CKPT
    if os.path.exists(best_path):
        return best_path
    if os.path.exists(last_path):
        return last_path
    raise FileNotFoundError(f"No checkpoint found. Looked for {best_path} and {last_path}")


# =========================
# Main
# =========================

def main():
    # Initialize evaluation device
    device = torch.device(DEVICE)
    print(f"[Device] {device}")

    # Create experiment-specific save dir
    config_name = get_config_name()
    exp_save_dir = os.path.join(SAVE_DIR, config_name) if config_name != "baseline" else SAVE_DIR
    os.makedirs(exp_save_dir, exist_ok=True)

    ckpt_path = resolve_checkpoint()
    print(f"[Checkpoint] {ckpt_path}")

    eval_rows = read_protocol(EVAL_PROTOCOL_TSV)
    print(f"[Protocol] eval={len(eval_rows)}")

    full_eval_ds = ASVspoof5Dataset(eval_rows, EVAL_AUDIO_ROOT, random_crop=EVAL_RANDOM_CROP)
    full_eval_loader = DataLoader(full_eval_ds, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=collate_pad)

    # WavLM
    wavlm = WavLMFrontEnd(WAVLM_NAME, WAVLM_LAYER, device, freeze=FREEZE_WAVLM)
    wavlm.eval()

    # infer embedding dim D
    with torch.no_grad():
        dummy = torch.zeros(1, int(MAX_SECONDS * SAMPLE_RATE), device=device)
        dummy_len = torch.tensor([dummy.size(1)], device=device)
        h, _ = wavlm(dummy, dummy_len)
        D = h.size(-1)
    print(f"[WavLM] {WAVLM_NAME} layer={WAVLM_LAYER} -> D={D}")

    model = CM3(D, CM_CHANNELS, CM_KERNEL, DROPOUT, NUM_CLASSES).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["cm_state"], strict=True)
    print(f"[Checkpoint] loaded epoch {ckpt.get('epoch', 'unknown')}")

    full_ev_pooled, full_ev_att = evaluate(full_eval_loader, wavlm, model, device, "FullEval")

    print(
        f"\n[Final full-set EER] Eval pooled: {full_ev_pooled*100:.2f}% | ckpt={ckpt_path}"
    )

    final_report = os.path.join(exp_save_dir, "full_eval_metrics.txt")
    with open(final_report, "w", encoding="utf-8") as f:
        f.write(f"checkpoint\t{ckpt_path}\n")
        f.write(f"eval_pooled_eer\t{full_ev_pooled:.8f}\n")
        f.write("\n[eval_per_attack_eer]\n")
        for k in sorted(full_ev_att.keys()):
            f.write(f"{k}\t{full_ev_att[k]:.8f}\n")
    print(f"Saved final full-set metrics: {final_report}")

    print("\nDone.")



if __name__ == "__main__":
    main()
