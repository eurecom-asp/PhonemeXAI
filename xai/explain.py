#!/usr/bin/env python3

import os
import argparse
from pathlib import Path

# Optional: point ESPEAK_BUILD at a source build of espeak-ng (needed by the
# Bournemouth Forced Aligner) if it is not installed system-wide.
ESPEAK_BUILD = os.environ.get("ESPEAK_BUILD", "")
if ESPEAK_BUILD:
    os.environ['PATH'] = f"{ESPEAK_BUILD}/bin:" + os.environ.get('PATH', '')
    os.environ['LD_LIBRARY_PATH'] = (
        f"{ESPEAK_BUILD}/lib:"
        + os.environ.get('LD_LIBRARY_PATH', '')
    )
    os.environ.setdefault(
        'ESPEAK_DATA_PATH',
        f"{ESPEAK_BUILD}/share/espeak-ng-data"
    )
CACHE_ROOT = os.environ.get("PHONEMEXAI_CACHE", os.path.expanduser("~/.cache"))
os.environ.setdefault("HF_HOME", os.path.join(CACHE_ROOT, "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(CACHE_ROOT, "huggingface", "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(CACHE_ROOT, "huggingface", "transformers"))
os.environ.setdefault("TORCH_HOME", os.path.join(CACHE_ROOT, "torch"))
os.makedirs(os.environ["HF_HOME"], exist_ok=True)
os.makedirs(os.environ["HUGGINGFACE_HUB_CACHE"], exist_ok=True)
os.makedirs(os.environ["TRANSFORMERS_CACHE"], exist_ok=True)
os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)

import json
import numpy as np
import gc
import torch
import torch.nn as nn
import torchaudio
import matplotlib.pyplot as plt
import hashlib


import whisper
from transformers import AutoModel
from bournemouth_aligner import PhonemeTimestampAligner


# Set ASVSPOOF5_ROOT to the folder containing flac_D/, flac_E/ and ASVspoof5_protocols/
ASVSPOOF5_ROOT = os.environ.get("ASVSPOOF5_ROOT", "./data/ASVspoof5")
PROTOCOL_DEV = os.path.join(ASVSPOOF5_ROOT, "ASVspoof5_protocols", "ASVspoof5.dev.track_1.tsv")
PROTOCOL_EVAL = os.path.join(ASVSPOOF5_ROOT, "ASVspoof5_protocols", "ASVspoof5.eval.track_1.tsv")

# default example, only used for single file runs
AUDIO_PATH = os.path.join(ASVSPOOF5_ROOT, "flac_E", "E_0009977947.flac")
OUT_DIR    = "./outputs/single/E_0009977947"

OUT_ROOT = "./outputs/explain"

# trained detector checkpoint (see checkpoints/README.md)
CM3_CKPT   = os.environ.get("CM_CKPT", "./checkpoints/scheduler_cap512/CM3_best.pt")

# Bournemouth Forced Aligner (CUPE) checkpoint. None = the aligner's "en-us"
# preset, which downloads en_libri1000_ua01c_e4_val_GER=0.2186.ckpt from
# https://huggingface.co/Tabahi/CUPE-2i (the model used in the paper).
BFA_CKPT = os.environ.get("BFA_CKPT") or None

WHISPER_CACHE_DIR = os.path.join(CACHE_ROOT, "whisper")

# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000

# HF model id or a local snapshot path (paper: revision 4c66d4806a428f2e922ccfa1a962776e232d487b)
WAVLM_NAME = os.environ.get("WAVLM_NAME", "microsoft/wavlm-base-plus")
WAVLM_LAYER = -1

HOP_LENGTH = 160
N_MELS = 80

# ============================================================
# WavLM front-end
# ============================================================

class WavLMFrontEnd(nn.Module):
    def __init__(self, name=WAVLM_NAME, layer=WAVLM_LAYER, freeze=True, device="cpu"):
        super().__init__()
        self.layer = layer
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(name, use_safetensors=True).to(self.device).eval()
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, wavs, lengths):
        """
        wavs: (B,N)
        lengths: (B,)
        returns:
          h: (B,T,D)
          pad_mask: (B,T) True = pad
        """
        wavs = wavs.to(self.device).float()
        lengths = lengths.to(self.device).long()

        B, Nmax = wavs.shape
        t = torch.arange(Nmax, device=self.device).unsqueeze(0)
        attn_mask = (t < lengths.unsqueeze(1)).long()

        out = self.model(input_values=wavs, attention_mask=attn_mask, output_hidden_states=True)
        h = out.hidden_states[self.layer]  # (B,T,D)

        T = h.size(1)
        ratio = T / max(int(Nmax), 1)
        valid_T = torch.clamp((lengths.float() * ratio).long(), min=1, max=T)

        tt = torch.arange(T, device=self.device).unsqueeze(0)
        pad_mask = (tt >= valid_T.unsqueeze(1))
        return h, pad_mask


# ============================================================
# CM3 (CNN)
# ============================================================

class CM3(nn.Module):
    """
    2-class logits: [bonafide, spoof]
    """
    def __init__(self, d_in, c=512, k=5, dropout=0.2):
        super().__init__()
        self.in_proj = nn.Linear(d_in, c)
        self.conv = nn.Conv1d(c, c, kernel_size=k, padding=k // 2)
        self.act = nn.GELU()
        self.head = nn.Sequential(
            nn.LayerNorm(c),
            nn.Linear(c, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, h, pad_mask):
        x = self.in_proj(h)           # (B,T,C)
        x = x.transpose(1, 2)         # (B,C,T)
        x = self.conv(x)              # (B,C,T)
        x = self.act(x)
        x = x.transpose(1, 2)         # (B,T,C)

        valid = (~pad_mask).unsqueeze(-1).float()
        denom = valid.sum(dim=1).clamp_min(1.0)
        pooled = (x * valid).sum(dim=1) / denom  # (B,C)

        logits = self.head(pooled)               # (B,2)
        return logits


# ============================================================
# Whisper -> BFA phonemes (cached)
# ============================================================

def whisper_to_json(audio_path: str, out_json_path: str, whisper_model=None, download_root=None):
    if whisper_model is None:
        if download_root is not None:
            os.makedirs(download_root, exist_ok=True)
        whisper_model = whisper.load_model("turbo", download_root=download_root)
    result = whisper_model.transcribe(audio_path)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return out_json_path

def bfa_from_whisper(audio_path: str, whisper_json_path: str, out_ph_json_path: str, bfa_extractor=None, bfa_ckpt=BFA_CKPT):
    if bfa_extractor is None:
        bfa_extractor = PhonemeTimestampAligner(cupe_ckpt_path=bfa_ckpt)
    bfa_extractor.process_srt_file(whisper_json_path, audio_path, out_ph_json_path)
    return out_ph_json_path

def load_phoneme_ts(bfa_json_path: str):
    """
    Returns phoneme_ts list with keys start_ms/end_ms/ipa_label/phoneme_label
    for the whole utterance (all Whisper segments; times are absolute).
    """
    with open(bfa_json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    segs = obj.get("segments", [])
    if not segs:
        raise ValueError(f"No segments in {bfa_json_path}")
    phoneme_ts = [ph for seg in segs for ph in seg.get("phoneme_ts", [])]
    if not phoneme_ts:
        raise ValueError(f"No phoneme_ts in {bfa_json_path}")
    return phoneme_ts


# ============================================================
# Grad-CAM (1D, hook-based)
# ============================================================

def frame_times(num_frames: int, wav_len_samples: int, sr: int) -> np.ndarray:
    dur = wav_len_samples / float(sr)
    if num_frames <= 1:
        return np.array([0.0], dtype=np.float32)
    return np.linspace(0.0, dur, num_frames, dtype=np.float32)

def compute_temporal_gradcam_1d(wavlm, cm3, wav, length, target_class: int):
    """
    Hook-based Grad-CAM on cm3.conv.
    Returns cam_t (T,) in [0,1] and tsec (T,)
    """
    device = wav.device
    wavs = wav.unsqueeze(0)
    lengths = torch.tensor([length], device=device)

    with torch.no_grad():
        h, pad_mask = wavlm(wavs, lengths)  # (1,T,D), (1,T)

    cm3.eval()

    activations = {}
    gradients = {}

    def fwd_hook(module, inp, out):
        activations["A"] = out  # (1,C,T)

    def bwd_hook(module, grad_in, grad_out):
        gradients["dA"] = grad_out[0]  # (1,C,T)

    h1 = cm3.conv.register_forward_hook(fwd_hook)
    h2 = cm3.conv.register_full_backward_hook(bwd_hook)

    logits = cm3(h, pad_mask)          # (1,2)
    score = logits[0, target_class]    # scalar

    cm3.zero_grad(set_to_none=True)
    score.backward()

    h1.remove()
    h2.remove()

    A  = activations["A"]      # (1,C,T)
    dA = gradients["dA"]       # (1,C,T)

    alpha = dA.mean(dim=2)     # (1,C)
    
    cam = torch.relu((alpha.unsqueeze(-1) * A).sum(dim=1))  # (1,T)
    cam_raw = cam[0].detach().cpu().numpy()

    pm = pad_mask[0].detach().cpu().numpy().astype(bool)
    cam_raw[pm] = 0.0

    raw_sum = float(cam_raw.sum())
    raw_max = float(cam_raw.max()) if cam_raw.size > 0 else 0.0
    valid_count = int((~pm).sum())
    raw_mean_valid = float(raw_sum / max(valid_count, 1))

    cam_t = cam_raw.copy()
    mx = cam_t.max()
    if mx > 0:
        cam_t = cam_t / mx

    T = cam_t.shape[0]
    tsec = frame_times(T, length, SR)
    stats = {
        "raw_sum": raw_sum,
        "raw_max": raw_max,
        "raw_mean_valid": raw_mean_valid,
        "valid_frames": valid_count,
    }
    return cam_t.astype(np.float32), tsec.astype(np.float32), h, pad_mask, stats, cam_raw.astype(np.float32)


def top_mass_ratio(cam_t, frac=0.10, eps=1e-12):
    cam = np.asarray(cam_t, dtype=np.float64)
    total = float(cam.sum())
    if total <= eps:
        return 0.0, 0, 0.0
    n = int(cam.shape[0])
    k = max(1, int(np.ceil(frac * n)))
    top_sum = float(np.partition(cam, -k)[-k:].sum())
    return top_sum / (total + eps), k, total


def save_gradcam_diagnostics(out_dir, diagnostics):
    txt_path = os.path.join(out_dir, "gradcam_diagnostics.txt")
    json_path = os.path.join(out_dir, "gradcam_diagnostics.json")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Classifier confidence\n")
        f.write(f"predicted_label: {diagnostics['predicted_label']}\n")
        f.write(f"prob_bonafide: {diagnostics['prob_bonafide']:.6f}\n")
        f.write(f"prob_spoof: {diagnostics['prob_spoof']:.6f}\n")
        f.write(f"logit_margin_bf_minus_sp: {diagnostics['logit_margin_bf_minus_sp']:.6f}\n\n")

        f.write("Raw Grad-CAM strength (before per-class normalization)\n")
        f.write(f"cam_bf_raw_sum: {diagnostics['cam_bf_raw_sum']:.6f}\n")
        f.write(f"cam_sp_raw_sum: {diagnostics['cam_sp_raw_sum']:.6f}\n")
        f.write(f"cam_bf_raw_max: {diagnostics['cam_bf_raw_max']:.6f}\n")
        f.write(f"cam_sp_raw_max: {diagnostics['cam_sp_raw_max']:.6f}\n")
        f.write(f"cam_bf_raw_mean_valid: {diagnostics['cam_bf_raw_mean_valid']:.6f}\n")
        f.write(f"cam_sp_raw_mean_valid: {diagnostics['cam_sp_raw_mean_valid']:.6f}\n")
        f.write(f"spoof_evidence_share_raw: {diagnostics['spoof_evidence_share_raw']:.6f}\n")
        f.write(f"bonafide_evidence_share_raw: {diagnostics['bonafide_evidence_share_raw']:.6f}\n\n")

        f.write("Concentration of normalized CAM over time\n")
        f.write(
            f"cam_bf_top{diagnostics['top_frac_percent']}pct_mass_ratio: "
            f"{diagnostics['cam_bf_top_mass_ratio']:.6f} (top_k={diagnostics['cam_bf_top_k']})\n"
        )
        f.write(
            f"cam_sp_top{diagnostics['top_frac_percent']}pct_mass_ratio: "
            f"{diagnostics['cam_sp_top_mass_ratio']:.6f} (top_k={diagnostics['cam_sp_top_k']})\n"
        )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    return txt_path, json_path


# ============================================================
# Mel spectrogram + time axis + interpolation
# ============================================================

def compute_melspec(wav, sr=16000, n_mels=80, n_fft=400, hop_length=160, win_length=400):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
        n_mels=n_mels, power=2.0
    ).to(wav.device)
    M = mel(wav.unsqueeze(0))          # (1, n_mels, Tm)
    M = torch.log(M + 1e-6)
    return M[0].detach().cpu().numpy() # (n_mels, Tm)

def mel_times(Tm, sr=16000, hop_length=160):
    return (np.arange(Tm) * hop_length) / float(sr)

def interp_cam(cam_t, t_src, t_dst):
    return np.interp(t_dst, t_src, cam_t, left=0.0, right=0.0)

def cam_diff(cam_bf, cam_sp):
    return np.clip(cam_sp - cam_bf, -1.0, 1.0)


# ============================================================
# Phoneme overlay (BFA phoneme_ts format)
# ============================================================

def draw_phoneme_labels(
    ax,
    phoneme_ts,
    min_dur=0.08,
    fontsize=13,
    skip_sil=True,
    min_gap_sec=0.14,
    y_pos=1.015,
    x_start=None,
    x_end=None,
):
    if not phoneme_ts:
        return

    # boundary lines (all)
    for ph in phoneme_ts:
        s = ph["start_ms"] / 1000.0
        ax.axvline(s, color="red", linewidth=0.9, alpha=0.6)

    ax.axvline(phoneme_ts[-1]["end_ms"] / 1000.0, color="red", linewidth=0.9, alpha=0.6)

    # labels (single neat row + de-overlap by minimum time gap)
    last_mid = -1e9
    for ph in phoneme_ts:
        s = ph["start_ms"] / 1000.0
        e = ph["end_ms"] / 1000.0
        if (e - s) < min_dur:
            continue

        lab = ph.get("ipa_label") or ph.get("phoneme_label") or ""
        if not lab:
            continue
        if skip_sil and lab.upper() in ("SIL", "SP", "SPN"):
            continue

        mid = 0.5 * (s + e)
        if x_start is not None and mid < float(x_start):
            continue
        if x_end is not None and mid > float(x_end):
            continue
        if (mid - last_mid) < min_gap_sec:
            continue
        last_mid = mid

        ax.text(
            mid, y_pos, lab,
            transform=ax.get_xaxis_transform(),
            ha="center", va="bottom",
            fontsize=fontsize,
            color="white",
            bbox=dict(facecolor="red", edgecolor="none", alpha=0.85, boxstyle="round,pad=0.20"),
            clip_on=False
        )


def _resolve_time_window(t_axis, start_sec=0.0, duration_sec=0.0):
    if t_axis.size == 0:
        return 0.0, 0.0
    t0 = float(t_axis[0])
    t1 = float(t_axis[-1])
    start = max(float(start_sec), t0)
    if duration_sec is None or float(duration_sec) <= 0.0:
        end = t1
    else:
        end = min(start + float(duration_sec), t1)
    if end <= start:
        end = min(start + 0.01, t1)
    return start, end


def _slice_phonemes_in_window(phoneme_ts, start_sec, end_sec):
    return [
        ph for ph in phoneme_ts
        if (ph["end_ms"] / 1000.0) >= start_sec and (ph["start_ms"] / 1000.0) <= end_sec
    ]


def whisper_json_to_text(whisper_json_path: str, out_text_path: str):
    text_parts = []
    with open(whisper_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    for seg in payload.get("segments", []):
        t = str(seg.get("text", "")).strip()
        if t:
            text_parts.append(t)

    text = " ".join(text_parts).strip()
    with open(out_text_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return out_text_path, text

def whisper_json_to_segment_text(
    whisper_json_path: str,
    out_text_path: str,
    start_sec: float,
    end_sec: float,
):
    with open(whisper_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    text_parts = []
    for seg in payload.get("segments", []):
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start))

        overlaps = (seg_end >= start_sec) and (seg_start <= end_sec)
        if not overlaps:
            continue

        seg_text = str(seg.get("text", "")).strip()
        if seg_text:
            text_parts.append(seg_text)

    text = " ".join(text_parts).strip()
    with open(out_text_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return out_text_path, text


# ============================================================
# Figures (WavLM + CAM, Mel + CAM, Mel + Diff-CAM, Raw CAM magnitude)
# ============================================================

def save_wavlm_cam_figure(h, tsec, cam_bf, cam_sp, pad_mask, out_path, max_dims=96):
    if h.ndim == 3:
        h = h[0]  # (T,D)
    h_np = h.detach().float().cpu().numpy()
    pm = pad_mask[0].detach().cpu().numpy().astype(bool)

    cam_bf = cam_bf.copy(); cam_bf[pm] = 0.0
    cam_sp = cam_sp.copy(); cam_sp[pm] = 0.0

    T, D = h_np.shape
    if D > max_dims:
        idx = np.linspace(0, D - 1, max_dims).astype(int)
        h_show = h_np[:, idx]
    else:
        h_show = h_np

    # z-score per dimension for viz
    mu = h_show.mean(axis=0, keepdims=True)
    sd = h_show.std(axis=0, keepdims=True) + 1e-6
    h_show = (h_show - mu) / sd

    img = h_show.T  # (Dshow, T)

    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)

    def panel(ax, cam, title, line_color):
        ax.imshow(img, aspect="auto", origin="lower",
                  extent=[tsec[0], tsec[-1], 0, img.shape[0]],
                  interpolation="nearest")
        ax.set_ylabel(f"WavLM dims (shown={img.shape[0]})")
        ax.set_title(title)

        ax2 = ax.twinx()
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("Grad-CAM")
        ax2.plot(tsec, cam, color=line_color, linewidth=2.5, alpha=0.85)
        ax2.fill_between(tsec, 0.0, cam, color=line_color, alpha=0.18)

    panel(axes[0], cam_bf, "WavLM + Grad-CAM (evidence BONAFIDE / class 0)", "lime")
    panel(axes[1], cam_sp, "WavLM + Grad-CAM (evidence SPOOF / class 1)", "red")

    axes[1].set_xlabel("Time (sec)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def save_melspec_cam_figure(
    mel,
    t_mel,
    cam_bf,
    cam_sp,
    phoneme_ts,
    out_path,
    label_fontsize=13,
    label_min_dur=0.05,
    label_min_gap_sec=0.05,
    plot_start_sec=0.0,
    plot_duration_sec=0.0,
):
    fig, axes = plt.subplots(2, 1, figsize=(18, 9), sharex=True)
    win_start, win_end = _resolve_time_window(t_mel, plot_start_sec, plot_duration_sec)
    phoneme_ts_win = _slice_phonemes_in_window(phoneme_ts, win_start, win_end)

    def panel(ax, cam, title, color):
        ax.imshow(mel, aspect="auto", origin="lower",
                  extent=[t_mel[0], t_mel[-1], 0, mel.shape[0]],
                  interpolation="nearest")
        ax.set_ylabel("Mel bins", fontsize=15)
        ax.set_title(title, fontsize=20, fontweight="bold", pad=24)
        ax.set_xlim(win_start, win_end)

        draw_phoneme_labels(
            ax,
            phoneme_ts_win,
            min_dur=label_min_dur,
            fontsize=label_fontsize,
            skip_sil=True,
            min_gap_sec=label_min_gap_sec,
            y_pos=1.005,
            x_start=win_start,
            x_end=win_end,
        )

        ax2 = ax.twinx()
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("Grad-CAM", fontsize=15)
        ax2.plot(t_mel, cam, color=color, linewidth=2.5, alpha=0.85)
        ax2.fill_between(t_mel, 0.0, cam, color=color, alpha=0.18)
        ax.tick_params(axis="both", labelsize=14)
        ax2.tick_params(axis="y", labelsize=14)

    panel(axes[0], cam_bf, "Mel + Grad-CAM (BONAFIDE / class 0)", "lime")
    panel(axes[1], cam_sp, "Mel + Grad-CAM (SPOOF / class 1)", "red")

    axes[1].set_xlabel("Time (sec)", fontsize=15)
    fig.subplots_adjust(top=0.92, hspace=0.25, bottom=0.10)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

def save_melspec_diffcam_figure(
    mel,
    t_mel,
    diff_cam,
    phoneme_ts,
    out_path,
    label_fontsize=8,
    label_min_dur=0.06,
    label_min_gap_sec=0.08,
    plot_start_sec=0.0,
    plot_duration_sec=0.0,
):
    fig, ax = plt.subplots(1, 1, figsize=(16, 3.5))
    win_start, win_end = _resolve_time_window(t_mel, plot_start_sec, plot_duration_sec)
    phoneme_ts_win = _slice_phonemes_in_window(phoneme_ts, win_start, win_end)

    ax.imshow(mel, aspect="auto", origin="lower",
              extent=[t_mel[0], t_mel[-1], 0, mel.shape[0]],
              interpolation="nearest")
    ax.set_ylabel("Mel bins")
    ax.set_xlabel("Time (sec)")
    ax.set_title("Mel + Diff-CAM (spoof − bonafide)")

    draw_phoneme_labels(
        ax,
        phoneme_ts_win,
        min_dur=label_min_dur,
        fontsize=label_fontsize,
        skip_sil=True,
        min_gap_sec=label_min_gap_sec,
    )

    ax2 = ax.twinx()
    ax2.set_ylabel("Diff-CAM")
    ax2.set_ylim(-1.05, 1.05)

    ax2.plot(t_mel, diff_cam, color="black", linewidth=2.0, alpha=0.85)
    ax2.fill_between(t_mel, 0.0, diff_cam, where=(diff_cam >= 0), color="red", alpha=0.22)
    ax2.fill_between(t_mel, 0.0, diff_cam, where=(diff_cam < 0),  color="lime", alpha=0.22)
    ax.set_xlim(win_start, win_end)
    ax.tick_params(axis="both", labelsize=11)
    ax2.tick_params(axis="y", labelsize=11)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def save_raw_cam_magnitude_figure(tsec, cam_bf_raw, cam_sp_raw, out_path, top_frac=0.10):
    fig, axes = plt.subplots(2, 1, figsize=(16, 5.5), sharex=True)

    global_max = float(max(np.max(cam_bf_raw), np.max(cam_sp_raw), 1e-8))

    def panel(ax, cam_raw, title, color):
        n = int(cam_raw.shape[0])
        k = max(1, int(np.ceil(top_frac * n)))
        top_idx = np.argpartition(cam_raw, -k)[-k:]

        top_mask = np.zeros(n, dtype=bool)
        top_mask[top_idx] = True

        ax.plot(tsec, cam_raw, color=color, linewidth=2.0, alpha=0.9)
        ax.fill_between(tsec, 0.0, cam_raw, color=color, alpha=0.18)
        ax.scatter(tsec[top_mask], cam_raw[top_mask], s=12, color="black", alpha=0.65, label=f"top {int(top_frac*100)}% frames")
        ax.set_ylim(0.0, global_max * 1.05)
        ax.set_ylabel("Raw CAM")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, fontsize=8)

    panel(axes[0], cam_bf_raw, "Raw Grad-CAM magnitude (BONAFIDE class)", "lime")
    panel(axes[1], cam_sp_raw, "Raw Grad-CAM magnitude (SPOOF class)", "red")

    axes[1].set_xlabel("Time (sec)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ============================================================
# Phoneme aggregation (uses phoneme_ts format)
# ============================================================

def phoneme_ts_to_segments(phoneme_ts, use_ipa=True):
    segs = []
    for ph in phoneme_ts:
        s = ph["start_ms"] / 1000.0
        e = ph["end_ms"] / 1000.0
        p = ph.get("ipa_label") if use_ipa else ph.get("phoneme_label")
        if p is None:
            p = ph.get("phoneme_label", "")
        if not p:
            continue
        segs.append({"p": str(p), "s": float(s), "e": float(e)})
    segs.sort(key=lambda x: x["s"])
    return segs

def score_segments(cam_t, t_sec, segments):
    """Importance of each aligned segment: mean CAM over its frames.

    Returns one value per segment, None if the segment contains no frame.
    """
    scores = []
    for seg in segments:
        idx = np.where((t_sec >= seg["s"]) & (t_sec < seg["e"]))[0]
        scores.append(float(cam_t[idx].mean()) if idx.size else None)
    return scores

def aggregate_cam_to_phonemes(cam_t, t_sec, segments):
    """Frequency-normalized phoneme scores for one utterance.

    Segment scores are averaged over the occurrences of each phoneme, so a
    phoneme does not score higher because it is longer or occurs more often.
    """
    per_phoneme = {}
    for seg, score in zip(segments, score_segments(cam_t, t_sec, segments)):
        if score is not None:
            per_phoneme.setdefault(seg["p"], []).append(score)
    return {p: float(np.mean(v)) for p, v in per_phoneme.items()}

def save_segment_scores(out_dir, segments, sc_bf, sc_sp):
    """Save one bona fide-CAM and one spoof-CAM score per aligned segment."""
    path = os.path.join(out_dir, "segment_scores.json")
    payload = [
        {"phoneme": seg["p"], "start_sec": seg["s"], "end_sec": seg["e"],
         "bonafide_cam": bf, "spoof_cam": sp}
        for seg, bf, sp in zip(segments, sc_bf, sc_sp)
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return path

def ranked(d):
    return sorted(d.items(), key=lambda x: x[1], reverse=True)

def save_phoneme_rankings(out_dir, bf_top, sp_top, diff_pos_top, diff_neg_top):
    txt_path = os.path.join(out_dir, "phoneme_rankings.txt")
    json_path = os.path.join(out_dir, "phoneme_rankings.json")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Top phonemes contributing to BONAFIDE decision (CAM_bf):\n")
        f.write(", ".join([f"{p}:{v:.4f}" for p, v in bf_top]) + "\n\n")

        f.write("Top phonemes contributing to SPOOF decision (CAM_sp):\n")
        f.write(", ".join([f"{p}:{v:.4f}" for p, v in sp_top]) + "\n\n")

        f.write("Top phonemes pushing SPOOF (Diff-CAM positive):\n")
        f.write(", ".join([f"{p}:{v:.4f}" for p, v in diff_pos_top]) + "\n\n")

        f.write("Top phonemes pushing BONAFIDE (Diff-CAM negative):\n")
        f.write(", ".join([f"{p}:{v:.4f}" for p, v in diff_neg_top]) + "\n")

    payload = {
        "top_bonafide_cam": [{"phoneme": p, "score": float(v)} for p, v in bf_top],
        "top_spoof_cam": [{"phoneme": p, "score": float(v)} for p, v in sp_top],
        "top_diffcam_spoof_positive": [{"phoneme": p, "score": float(v)} for p, v in diff_pos_top],
        "top_diffcam_bonafide_negative": [{"phoneme": p, "score": float(v)} for p, v in diff_neg_top],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return txt_path, json_path


# ============================================================
# MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run CM3xAI explanations for one file or full ASVspoof5 dev/eval sets."
    )
    parser.add_argument(
        "--run-set",
        choices=["single", "dev", "eval", "both"],
        default="single",
        help="What to process: one file, full dev, full eval, or dev+eval.",
    )
    parser.add_argument(
        "--audio-path",
        default=AUDIO_PATH,
        help="Input audio path when --run-set=single.",
    )
    parser.add_argument(
        "--out-dir",
        default=OUT_DIR,
        help="Output directory when --run-set=single.",
    )
    parser.add_argument(
        "--asvspoof5-root",
        default=ASVSPOOF5_ROOT,
        help="ASVspoof5 root containing flac_D and flac_E folders.",
    )
    parser.add_argument(
        "--out-root",
        default=OUT_ROOT,
        help="Output root used for batch runs (dev/eval/both).",
    )
    parser.add_argument(
        "--protocol-dev",
        default=PROTOCOL_DEV,
        help="ASVspoof5 dev protocol TSV (speaker_id in col-1, utt_id in col-2).",
    )
    parser.add_argument(
        "--protocol-eval",
        default=PROTOCOL_EVAL,
        help="ASVspoof5 eval protocol TSV (speaker_id in col-1, utt_id in col-2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of files to process (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute outputs even if diagnostics already exist.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of parallel workers. Each gets a shard of files.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Which shard this worker processes (0-indexed, range: [0, num-shards)).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip PNG figure generation (faster).",
    )
    parser.add_argument(
        "--label-fontsize",
        type=float,
        default=13.0,
        help="Font size for phoneme labels on mel figures.",
    )
    parser.add_argument(
        "--label-min-dur",
        type=float,
        default=0.05,
        help="Minimum phoneme duration (sec) to display label.",
    )
    parser.add_argument(
        "--label-min-gap-sec",
        type=float,
        default=0.05,
        help="Minimum time gap (sec) between displayed labels to reduce overlap.",
    )
    parser.add_argument(
        "--plot-start-sec",
        type=float,
        default=0.0,
        help="Start time (sec) for mel-based plots.",
    )
    parser.add_argument(
        "--plot-duration-sec",
        type=float,
        default=2.5,
        help="Duration (sec) for mel-based plots. <=0 means full utterance.",
    )
    return parser.parse_args()


def discover_audio_files(run_set: str, asvspoof5_root: str, audio_path: str,
                          num_shards: int = 1, shard_index: int = 0):
    if run_set == "single":
        return [Path(audio_path)]

    root = Path(asvspoof5_root)
    targets = []
    if run_set in {"dev", "both"}:
        targets.extend(sorted((root / "flac_D").glob("*.flac")))
    if run_set in {"eval", "both"}:
        targets.extend(sorted((root / "flac_E").glob("*.flac")))
    
    # Apply sharding: hash filename to shard index
    if num_shards > 1:
        sharded = []
        for f in targets:

            h = int(hashlib.md5(f.stem.encode()).hexdigest(), 16)
            file_hash = h % num_shards

            # file_hash = hash(f.stem) % num_shards
            if file_hash == shard_index:
                sharded.append(f)
        targets = sharded
    
    return targets


def load_protocol_speaker_map(protocol_path: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    p = Path(protocol_path)
    if not p.exists():
        print(f"WARNING: protocol not found: {protocol_path}")
        return mapping

    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            speaker_id = parts[0].strip()
            utt_id = parts[1].strip()
            if not speaker_id or not utt_id:
                continue
            mapping[utt_id] = speaker_id
    return mapping


def build_speaker_lookup(run_set: str, protocol_dev: str, protocol_eval: str) -> dict[str, str]:
    if run_set == "single":
        return {}

    lookup: dict[str, str] = {}
    if run_set in {"dev", "both"}:
        lookup.update(load_protocol_speaker_map(protocol_dev))
    if run_set in {"eval", "both"}:
        lookup.update(load_protocol_speaker_map(protocol_eval))
    return lookup


def output_dir_for_audio(audio_path: Path, run_set: str, out_dir: str, out_root: str) -> Path:
    if run_set == "single":
        return Path(out_dir)
    return Path(out_root) / audio_path.stem


def load_models(device: torch.device):
    wavlm = WavLMFrontEnd(device=device).to(device).eval()
    with torch.no_grad():
        dummy_len = SR
        h0, _ = wavlm(
            torch.zeros(1, dummy_len, device=device),
            torch.tensor([dummy_len], device=device),
        )
        d_model = h0.size(-1)

    cm3 = CM3(d_model).to(device).eval()
    ckpt = torch.load(CM3_CKPT, map_location=device)
    cm3.load_state_dict(ckpt.get("cm_state", ckpt), strict=True)

    whisper_model = whisper.load_model("turbo", download_root=WHISPER_CACHE_DIR)  
    bfa_extractor = PhonemeTimestampAligner(cupe_ckpt_path=BFA_CKPT)

    return wavlm, cm3, whisper_model, bfa_extractor


def process_one_audio(
    audio_path: Path,
    out_dir: Path,
    device: torch.device,
    wavlm,
    cm3,
    whisper_model,
    bfa_extractor,
    speaker_id: str = "unknown",
    skip_figures: bool = False,
    label_fontsize: float = 13.0,
    label_min_dur: float = 0.05,
    label_min_gap_sec: float = 0.05,
    plot_start_sec: float = 0.0,
    plot_duration_sec: float = 2.5,
):
    os.makedirs(out_dir, exist_ok=True)
    audio_path_str = str(audio_path)
    out_dir_str = str(out_dir)

    # ---- Load audio
    wav, sr = torchaudio.load(audio_path_str)
    wav = wav.mean(dim=0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.to(device)
    length = wav.numel()

    # ---- Whisper + BFA (cached)
    whisper_json = os.path.join(out_dir_str, "whisper_output.srt.json")
    bfa_json     = os.path.join(out_dir_str, "phonemes.json")

    if not os.path.exists(whisper_json):
        whisper_to_json(
            audio_path_str,
            whisper_json,
            whisper_model=whisper_model,
            download_root=WHISPER_CACHE_DIR,
        )

    whisper_text_path, whisper_text = whisper_json_to_text(
        whisper_json,
        os.path.join(out_dir_str, "whisper_text.txt"),
    )

    if not os.path.exists(bfa_json):
        bfa_from_whisper(audio_path_str, whisper_json, bfa_json, bfa_extractor=bfa_extractor)

    phoneme_ts = load_phoneme_ts(bfa_json)
    segments = phoneme_ts_to_segments(phoneme_ts, use_ipa=True)

    # ---- CAMs on WavLM time
    cam_bf, tsec, h_plot, pad_mask, cam_bf_stats, cam_bf_raw = compute_temporal_gradcam_1d(wavlm, cm3, wav, length, target_class=0)
    cam_sp, _,    _,      _, cam_sp_stats, cam_sp_raw        = compute_temporal_gradcam_1d(wavlm, cm3, wav, length, target_class=1)

    with torch.no_grad():
        logits = cm3(h_plot, pad_mask)[0]
        probs = torch.softmax(logits, dim=0)

    prob_bf = float(probs[0].item())
    prob_sp = float(probs[1].item())
    logit_margin = float((logits[0] - logits[1]).item())
    pred_idx = int(torch.argmax(probs).item())
    pred_label = "bonafide" if pred_idx == 0 else "spoof"

    top_frac = 0.10
    bf_top_ratio, bf_top_k, _ = top_mass_ratio(cam_bf, frac=top_frac)
    sp_top_ratio, sp_top_k, _ = top_mass_ratio(cam_sp, frac=top_frac)
    raw_sum_total = cam_bf_stats["raw_sum"] + cam_sp_stats["raw_sum"] + 1e-12
    sp_share_raw = float(cam_sp_stats["raw_sum"] / raw_sum_total)
    bf_share_raw = float(cam_bf_stats["raw_sum"] / raw_sum_total)

    diagnostics = {
        "audio_path": audio_path_str,
        "utt_id": audio_path.stem,
        "speaker_id": speaker_id,
        "predicted_label": pred_label,
        "prob_bonafide": prob_bf,
        "prob_spoof": prob_sp,
        "logit_margin_bf_minus_sp": logit_margin,
        "cam_bf_raw_sum": cam_bf_stats["raw_sum"],
        "cam_sp_raw_sum": cam_sp_stats["raw_sum"],
        "cam_bf_raw_max": cam_bf_stats["raw_max"],
        "cam_sp_raw_max": cam_sp_stats["raw_max"],
        "cam_bf_raw_mean_valid": cam_bf_stats["raw_mean_valid"],
        "cam_sp_raw_mean_valid": cam_sp_stats["raw_mean_valid"],
        "bonafide_evidence_share_raw": bf_share_raw,
        "spoof_evidence_share_raw": sp_share_raw,
        "top_frac_percent": int(top_frac * 100),
        "cam_bf_top_mass_ratio": bf_top_ratio,
        "cam_sp_top_mass_ratio": sp_top_ratio,
        "cam_bf_top_k": int(bf_top_k),
        "cam_sp_top_k": int(sp_top_k),
    }

    np.save(os.path.join(out_dir_str, "cam_bonafide.npy"), cam_bf)
    np.save(os.path.join(out_dir_str, "cam_spoof.npy"), cam_sp)
    np.save(os.path.join(out_dir_str, "cam_times_sec.npy"), tsec)

    # ---- Mel + interpolate CAM to mel time
    mel = compute_melspec(wav, sr=SR, n_mels=N_MELS, hop_length=HOP_LENGTH)
    t_mel = mel_times(mel.shape[1], sr=SR, hop_length=HOP_LENGTH)
    segment_start_sec, segment_end_sec = _resolve_time_window(t_mel, plot_start_sec, plot_duration_sec)
    segment_text_path, segment_text = whisper_json_to_segment_text(
        whisper_json,
        os.path.join(out_dir_str, "whisper_text_segment.txt"),
        start_sec=segment_start_sec,
        end_sec=segment_end_sec,
    )

    diagnostics["segment_start_sec"] = float(segment_start_sec)
    diagnostics["segment_end_sec"] = float(segment_end_sec)
    diagnostics["segment_text"] = segment_text

    cam_bf_mel = interp_cam(cam_bf, tsec, t_mel)
    cam_sp_mel = interp_cam(cam_sp, tsec, t_mel)
    diff_mel   = cam_diff(cam_bf_mel, cam_sp_mel)

    # ---- Figures 
    if not skip_figures:
        save_wavlm_cam_figure(
            h=h_plot, tsec=tsec, cam_bf=cam_bf, cam_sp=cam_sp, pad_mask=pad_mask,
            out_path=os.path.join(out_dir_str, "wavlm_gradcam_bf_sp.png"),
            max_dims=128
        )

        save_melspec_cam_figure(
            mel=mel, t_mel=t_mel, cam_bf=cam_bf_mel, cam_sp=cam_sp_mel,
            phoneme_ts=phoneme_ts,
            out_path=os.path.join(out_dir_str, "mel_gradcam_bf_sp.png"),
            label_fontsize=label_fontsize,
            label_min_dur=label_min_dur,
            label_min_gap_sec=label_min_gap_sec,
            plot_start_sec=plot_start_sec,
            plot_duration_sec=plot_duration_sec,
        )

        save_melspec_diffcam_figure(
            mel=mel, t_mel=t_mel, diff_cam=diff_mel,
            phoneme_ts=phoneme_ts,
            out_path=os.path.join(out_dir_str, "mel_diffcam_sp_minus_bf.png"),
            label_fontsize=label_fontsize,
            label_min_dur=label_min_dur,
            label_min_gap_sec=label_min_gap_sec,
            plot_start_sec=plot_start_sec,
            plot_duration_sec=plot_duration_sec,
        )

        save_raw_cam_magnitude_figure(
            tsec=tsec,
            cam_bf_raw=cam_bf_raw,
            cam_sp_raw=cam_sp_raw,
            out_path=os.path.join(out_dir_str, "raw_gradcam_magnitude_bf_sp.png"),
            top_frac=0.10,
        )

    # ---- Phoneme importance
    imp_bf = aggregate_cam_to_phonemes(cam_bf, tsec, segments)
    imp_sp = aggregate_cam_to_phonemes(cam_sp, tsec, segments)
    imp_df = aggregate_cam_to_phonemes(diff_mel, t_mel, segments)

    bf_top = ranked(imp_bf)
    sp_top = ranked(imp_sp)
    diff_pos_top = ranked(imp_df)
    neg = {p: -v for p, v in imp_df.items() if v < 0}
    diff_neg_top = ranked(neg)

    save_segment_scores(
        out_dir_str, segments,
        sc_bf=score_segments(cam_bf, tsec, segments),
        sc_sp=score_segments(cam_sp, tsec, segments),
    )

    print("\nTop phonemes contributing to BONAFIDE decision (CAM_bf):")
    print(", ".join([f"{p}:{v:.4f}" for p, v in bf_top]))

    print("\nTop phonemes contributing to SPOOF decision (CAM_sp):")
    print(", ".join([f"{p}:{v:.4f}" for p, v in sp_top]))

    print("\nTop phonemes pushing SPOOF (Diff-CAM positive):")
    print(", ".join([f"{p}:{v:.4f}" for p, v in diff_pos_top]))

    print("\nTop phonemes pushing BONAFIDE (Diff-CAM negative):")
    print(", ".join([f"{p}:{v:.4f}" for p, v in diff_neg_top]))

    txt_path, json_path = save_phoneme_rankings(
        out_dir_str,
        bf_top=bf_top,
        sp_top=sp_top,
        diff_pos_top=diff_pos_top,
        diff_neg_top=diff_neg_top,
    )
    diag_txt_path, diag_json_path = save_gradcam_diagnostics(out_dir_str, diagnostics)

    print("\nGrad-CAM diagnostics:")
    print(
        f"prediction={pred_label}, p_bf={prob_bf:.4f}, p_sp={prob_sp:.4f}, "
        f"margin_bf-sp={logit_margin:.4f}"
    )
    print(
        f"raw_cam_sum bf={cam_bf_stats['raw_sum']:.4f}, sp={cam_sp_stats['raw_sum']:.4f}, "
        f"spoof_share={sp_share_raw:.4f}"
    )

    print(f"\nSaved outputs in: {out_dir_str}")
    if not skip_figures:
        print(" - wavlm_gradcam_bf_sp.png")
        print(" - mel_gradcam_bf_sp.png")
        print(" - mel_diffcam_sp_minus_bf.png")
        print(" - raw_gradcam_magnitude_bf_sp.png")
    print(f" - {os.path.basename(txt_path)}")
    print(f" - {os.path.basename(json_path)}")
    print(f" - {os.path.basename(diag_txt_path)}")
    print(f" - {os.path.basename(diag_json_path)}")
    print(f" - {os.path.basename(whisper_text_path)}")
    print(f" - {os.path.basename(segment_text_path)}")
    if whisper_text:
        print(f"Transcript: {whisper_text}")
    if segment_text:
        print(
            f"Segment transcript [{segment_start_sec:.2f}s-{segment_end_sec:.2f}s]: "
            f"{segment_text}"
        )


def main():
    args = parse_args()
    device = torch.device(DEVICE)

    # Validate sharding parameters
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"--shard-index must be in range [0, {args.num_shards})")

    audio_files = discover_audio_files(
        args.run_set, args.asvspoof5_root, args.audio_path,
        num_shards=args.num_shards, shard_index=args.shard_index
    )
    speaker_lookup = build_speaker_lookup(args.run_set, args.protocol_dev, args.protocol_eval)

    if not audio_files:
        raise FileNotFoundError("No audio files found for requested run-set.")

    if args.limit > 0:
        audio_files = audio_files[: args.limit]

    shard_info = f" (shard {args.shard_index}/{args.num_shards})" if args.num_shards > 1 else ""
    print(f"Processing {len(audio_files)} files{shard_info}...")

    wavlm, cm3, whisper_model, bfa_extractor = load_models(device)

    processed = 0
    skipped = 0
    failed = 0
    failures = []

    for idx, audio_path in enumerate(audio_files, start=1):
        out_dir = output_dir_for_audio(audio_path, args.run_set, args.out_dir, args.out_root)
        diag_json = out_dir / "gradcam_diagnostics.json"
        speaker_id = speaker_lookup.get(audio_path.stem, "unknown")
        if (not args.overwrite) and diag_json.exists():
            skipped += 1
            print(
                f"[{idx}/{len(audio_files)}] SKIP {audio_path} "
                f"(speaker={speaker_id}, existing diagnostics)"
            )
            continue

        print(f"[{idx}/{len(audio_files)}] RUN  {audio_path} (speaker={speaker_id})")
        try:
            process_one_audio(
                audio_path,
                out_dir,
                device,
                wavlm,
                cm3,
                whisper_model,
                bfa_extractor,
                speaker_id=speaker_id,
                skip_figures=args.skip_figures,
                label_fontsize=args.label_fontsize,
                label_min_dur=args.label_min_dur,
                label_min_gap_sec=args.label_min_gap_sec,
                plot_start_sec=args.plot_start_sec,
                plot_duration_sec=args.plot_duration_sec,
            )

            processed += 1
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            failed += 1
            failures.append({"audio": str(audio_path), "error": str(exc)})
            print(f"[{idx}/{len(audio_files)}] FAIL {audio_path}: {exc}")
            gc.collect()
            torch.cuda.empty_cache()

    summary = {
        "run_set": args.run_set,
        "num_requested": len(audio_files),
        "num_processed": processed,
        "num_skipped": skipped,
        "num_failed": failed,
        "failures": failures,
    }

    summary_dir = Path(args.out_dir if args.run_set == "single" else args.out_root)
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "run_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nRun summary:")
    print(f"  requested={len(audio_files)} processed={processed} skipped={skipped} failed={failed}")
    print(f"  summary_file={summary_path}")

if __name__ == "__main__":
    main()
