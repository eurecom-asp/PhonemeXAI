#!/usr/bin/env python3
"""Corpus-level statistical analysis of the Grad-CAM outputs of xai/explain.py.

Analyses performed
------------------
1. Phoneme CAM importance by attack
   - Segment score = mean CAM over its frames, averaged over the occurrences of
     each phoneme (frequency normalization)
   - For each phoneme: Kruskal-Wallis test across attacks, ranked by epsilon-squared
   - Post-hoc pairwise Mann-Whitney with Benjamini-Hochberg FDR
   - Heatmap: median spoof-cam score per phoneme × attack
2. Temporal position of peak CAM by attack
   - Normalised position of max spoof-cam frame (0 = start, 1 = end)
   - Test whether position distribution differs by attack (KW)
   - Violin / boxplot per attack
3. Silence / pause analysis
   - Whether SIL tokens carry disproportionate spoof-cam evidence
   - Fraction of spoof evidence in SIL tokens, by attack
4. Phoneme context analysis
   - At each utterance's peak-CAM frame: which phoneme is active,
     which precedes it, which follows it
   - Bigram frequencies per attack  

Outputs saved to --out-dir (default: ./outputs/stats).
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations, repeat
import math
from pathlib import Path
from typing import Any
from tqdm import tqdm

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except Exception:
    sns = None
    HAS_SEABORN = False

from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu, spearmanr

# ── Centralised chart style ──────────────────────────────────────────────────
# Edit ONLY this dict to change any visual property; the rest of the script
# reads from it.  Re-run after editing.

CHART_STYLE: dict[str, Any] = {
    # Resolution
    "dpi": 300,
    # Font sizes
    "title_fontsize":   20,
    "label_fontsize":   15,
    "tick_fontsize":    12,
    "legend_fontsize":  12,
    "annotation_fontsize": 15,
    # Colours
    "cmap_spoof":       "YlOrRd",       # heatmaps for spoof CAM
    "cmap_bonafide":    "YlGnBu",       # heatmaps for bonafide CAM
    "cmap_diverge":     "coolwarm",     # diverging (delta / lift)
    "cmap_rg_diverge":  "RdYlGn_r",    # red=bad green=good (rankings)
    "cmap_categorical": "tab20",        # categorical colour cycles
    "color_spoof":      "#E74C3C",
    "color_bonafide":   "#3498DB",
    "color_boundary":   "#E74C3C",
    "color_within":     "#2ECC71",
    "color_silence":    "#95A5A6",
    "color_voiced":     "#3498DB",
    "color_unvoiced":   "#E74C3C",
    "color_early":      "#4CAF50",
    "color_mid":        "#2196F3",
    "color_late":       "#FF5722",
    "color_accuracy":   "#4472C4",
    "color_chance":     "red",
    "color_gender":     ["#3498DB", "#E74C3C"],
    # Transparency
    "hist_alpha":       0.6,
    "bar_alpha":        0.85,
    # Violin inner
    "violin_inner":     "box",          # "box", "quartile", "point", "stick", None
    # Grid
    "grid_alpha":       0.3,
}


# constants ####################################################################

VOWEL_CHARS = set("aeiouæɑɒɔəɛɜɞɪʊʌyøœɨʉɯɐɚᵻ")
FRICATIVE_CHARS = set("fvszʃʒθðhçxɣħʕ")
STOP_CHARS = set("pbtdkɡgqʔ")
NASAL_CHARS = set("mnŋɲ")
LIQUID_GLIDE_CHARS = set("lrɹɾjwʍ")
AFFRICATE_STRINGS = ("tʃ", "dʒ", "ts", "dz", "tɕ", "dʑ")

SILENCE_TOKENS: frozenset[str] = frozenset({"SIL", "SP", "SPN", "", "-"})

_VOICED_CHARS = frozenset("aeiouæɑɒɔəɛɜɞɪʊʌyøœɨʉɯɐbdɡvzʒðdʒmnŋɲlrɹɾjwʍ")
_UNVOICED_CHARS = frozenset("ptkfsʃθtʃhçxɣ")

_DIACRITIC_TABLE = str.maketrans("", "", "ːˑˈˌ")


# ── helpers ──────────────────────────────────────────────────────────────────

def _is_valid_phoneme(label: str) -> bool:
    """Return True if *label* looks like a real phoneme (not a silence/pause token)."""
    if not label or not str(label).strip():
        return False
    return str(label).strip().upper() not in {s.upper() for s in SILENCE_TOKENS}


def _bh_correction(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR correction (standard step-up procedure).

    Returns adjusted p-values in the same order as input.
    All NaNs must be removed BEFORE calling this function.
    """
    n = len(pvalues)
    if n == 0:
        return []
    # Rank from smallest to largest
    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [0.0] * n
    cum_min = 1.0
    # Traverse from largest rank down, accumulating the running minimum
    for step, idx in enumerate(reversed(order)):
        rank = n - step          # 1-based rank of this p-value (largest first)
        adj = pvalues[idx] * n / rank
        cum_min = min(cum_min, adj)
        adjusted[idx] = cum_min
    return [min(p, 1.0) for p in adjusted]


def _apply_bh_to_rows(pair_rows: list[dict]) -> list[dict]:
    """Apply BH correction to a list of row-dicts that contain 'p_raw'.

    Handles NaNs safely by only correcting valid p-values and mapping
    results back via index — avoids the fragile manual j-counter pattern.
    Returns the same list with 'p_adj_bh' added in-place.
    """
    valid_indices = [i for i, r in enumerate(pair_rows) if not np.isnan(r.get("p_raw", np.nan))]
    valid_ps = [pair_rows[i]["p_raw"] for i in valid_indices]
    adj_ps = _bh_correction(valid_ps)
    for i, row in enumerate(pair_rows):
        row["p_adj_bh"] = np.nan
    for idx, adj_p in zip(valid_indices, adj_ps):
        pair_rows[idx]["p_adj_bh"] = adj_p
    return pair_rows


def _apply_bh_to_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply BH correction to a DataFrame's 'p_raw' column.

    FIX: replaces the pattern
        df["p_adj_bh"] = _bh_correction(df["p_raw"].dropna().tolist())
    which silently produces wrong-length assignments when NaNs are present.
    This version always returns a correctly-aligned Series.
    """
    rows = df.to_dict(orient="records")
    _apply_bh_to_rows(rows)
    df = df.copy()
    df["p_adj_bh"] = [r["p_adj_bh"] for r in rows]
    return df
    

def _phoneme_at_time(sec: float, phoneme_ts: list[dict]) -> str | None:
    """Return IPA label of phoneme active at `sec` (seconds)."""
    EPS = 1e-4  # 0.1 ms
    for ph in phoneme_ts:
        if ph["start_ms"] / 1000.0 - EPS <= sec <= ph["end_ms"] / 1000.0 + EPS:            
            return ph.get("ipa_label") or ph.get("phoneme_label")
    return None


def _neighbour_phonemes(
    peak_sec: float, phoneme_ts: list[dict]
) -> tuple[str | None, str | None, str | None]:
    """Return (prev_phoneme, peak_phoneme, next_phoneme) at `peak_sec`."""
    EPS = 1e-4

    for i, ph in enumerate(phoneme_ts):
        if ph["start_ms"] / 1000.0 - EPS <= peak_sec <= ph["end_ms"] / 1000.0 + EPS:
            label = ph.get("ipa_label") or ph.get("phoneme_label")
            prev_label = (
                (phoneme_ts[i - 1].get("ipa_label") or phoneme_ts[i - 1].get("phoneme_label"))
                if i > 0 else None
            )
            next_label = (
                (phoneme_ts[i + 1].get("ipa_label") or phoneme_ts[i + 1].get("phoneme_label"))
                if i < len(phoneme_ts) - 1 else None
            )
            return prev_label, label, next_label
    return None, None, None


def _load_phoneme_ts(phonemes_path: Path) -> list[dict]:
    with phonemes_path.open(encoding="utf-8") as f:
        obj = json.load(f)
    segs = obj.get("segments", [])
    if not segs:
        return []
    result = []
    for seg in segs:
        result.extend(seg.get("phoneme_ts", []))
    return result

def _phoneme_scores(
    cam: np.ndarray, tsec: np.ndarray, phoneme_ts: list[dict],
) -> dict[str, float]:
    """Frequency-normalized phoneme scores of one utterance.

    Each aligned segment scores the mean CAM over its frames. Segment scores
    are then averaged over the occurrences of each phoneme, which removes the
    effect of how often a phoneme occurs in the utterance. Segments that
    contain no CAM frame are skipped.
    """
    per_phoneme: dict[str, list[float]] = defaultdict(list)
    for ph in phoneme_ts:
        label = ph.get("ipa_label") or ph.get("phoneme_label")
        if not label or not _is_valid_phoneme(label):
            continue
        lo = np.searchsorted(tsec, ph["start_ms"] / 1000.0, side="left")
        hi = np.searchsorted(tsec, ph["end_ms"] / 1000.0, side="left")
        if hi > lo:
            per_phoneme[str(label)].append(float(cam[lo:hi].mean()))
    return {p: float(np.mean(v)) for p, v in per_phoneme.items()}


def _long_phoneme_scores(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (utterance, phoneme) with its spoof-CAM and bona fide-CAM score."""
    cols: dict[str, list] = {k: [] for k in
                             ("attack", "speaker_id", "phoneme", "score_sp", "score_bf")}
    for r in df.itertuples(index=False):
        sp, bf = r.phoneme_scores_sp or {}, r.phoneme_scores_bf or {}
        for ph in sp.keys() | bf.keys():
            cols["attack"].append(r.attack)
            cols["speaker_id"].append(r.speaker_id)
            cols["phoneme"].append(ph)
            cols["score_sp"].append(sp.get(ph, np.nan))
            cols["score_bf"].append(bf.get(ph, np.nan))
    return pd.DataFrame(cols)


def _cam_frac_on_silence(
    cam: np.ndarray,
    tsec: np.ndarray,
    phoneme_ts: list[dict],
) -> float:
    """Fraction of total CAM mass that falls on any silence/pause token.

    Counts SIL, SP, SPN, empty-string, and '-' — the full SILENCE_TOKENS set.
    """
    total = float(cam.sum())
    if total <= 0 or not phoneme_ts:
        return 0.0
    mass = 0.0
    for i, t in enumerate(tsec):
        label = _phoneme_at_time(float(t), phoneme_ts)
        # Treat None as silence (no phoneme aligned = gap)
        tok = (label or "").strip().upper()
        if tok in {s.upper() for s in SILENCE_TOKENS}:
            mass += float(cam[i])
    return mass / total


def _plot_heatmap(ax: Any, frame: pd.DataFrame, cmap: str, cbar_label: str) -> None:
    if HAS_SEABORN:
        sns.heatmap(
            frame, ax=ax, cmap=cmap, linewidths=0.3,
            cbar_kws={"label": cbar_label},
        )
        return
    arr = frame.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(frame.shape[1]))
    ax.set_xticklabels(frame.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(frame.shape[0]))
    ax.set_yticklabels(frame.index)
    plt.colorbar(im, ax=ax, label=cbar_label)


def _kw_epsilon_squared(h_stat: float, n: int, k: int) -> float:
    """Effect size ε² for Kruskal-Wallis: range [0, 1]."""
    if n <= k or np.isnan(h_stat):
        return np.nan
    return max((h_stat - k + 1) / (n - k), 0.0)


def _mw_rank_biserial(g1: np.ndarray, g2: np.ndarray) -> tuple[float, float, float]:
    """Return (u_stat, p_value, rank-biserial correlation r)."""
    u_stat, p_val = mannwhitneyu(g1, g2, alternative="two-sided")
    denom = len(g1) * len(g2)
    rbc = (2.0 * float(u_stat) / denom) - 1.0 if denom > 0 else np.nan
    return float(u_stat), float(p_val), float(rbc)


def _safe_log2(x: float, eps: float = 1e-12) -> float:
    return math.log2(max(x, eps))


def _cohen_d(g1: np.ndarray, g2: np.ndarray) -> float:
    """Cohen's d (positive = g1 > g2). Uses pooled SD."""
    if len(g1) < 2 or len(g2) < 2:
        return np.nan
    m1, m2 = float(np.mean(g1)), float(np.mean(g2))
    s1, s2 = float(np.std(g1, ddof=1)), float(np.std(g2, ddof=1))
    n1, n2 = len(g1), len(g2)
    pooled = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0.0 if m1 == m2 else math.copysign(1.0, m1 - m2)
    return (m1 - m2) / pooled


def _phonetic_category(label: str | None, debug_unknown: dict | None = None) -> str:
    """Classify a phoneme label into a broad phonetic category."""
    if label is None:
        if debug_unknown is not None:
            debug_unknown["none"] = debug_unknown.get("none", 0) + 1
        return "unknown"
    token = str(label).strip()
    if token.upper() in {s.upper() for s in SILENCE_TOKENS}:
        return "silence_pause"
    token = token.translate(_DIACRITIC_TABLE)
    if any(aff in token for aff in AFFRICATE_STRINGS):
        return "affricate"
    counts = {
        "vowel":       sum(ch in VOWEL_CHARS for ch in token),
        "fricative":   sum(ch in FRICATIVE_CHARS for ch in token),
        "stop":        sum(ch in STOP_CHARS for ch in token),
        "nasal":       sum(ch in NASAL_CHARS for ch in token),
        "liquid_glide": sum(ch in LIQUID_GLIDE_CHARS for ch in token),
    }
    best_cat, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count == 0:
        if debug_unknown is not None:
            debug_unknown[f"unrecognized:{label}"] = debug_unknown.get(f"unrecognized:{label}", 0) + 1
        return "unknown"
    nonzero = [k for k, v in counts.items() if v > 0]
    if len(nonzero) > 1:
        # Vowel wins if no obstruent co-occurs
        if counts["vowel"] > 0 and counts["fricative"] == 0 and counts["stop"] == 0 and counts["nasal"] == 0:
            return "vowel"
        return "cluster_mixed"
    return best_cat


def _voice_feature(label: str | None) -> str:
    """Classify phoneme as voiced / unvoiced / silence / unknown."""
    if label is None:
        return "unknown"
    token = str(label).strip()
    if token.upper() in {s.upper() for s in SILENCE_TOKENS}:
        return "silence"
    token_clean = token.translate(_DIACRITIC_TABLE)
    if any(ch in _VOICED_CHARS for ch in token_clean):
        return "voiced"
    if any(ch in _UNVOICED_CHARS for ch in token_clean):
        return "unvoiced"
    return "unknown"


def _load_whisper_segments(whisper_path: Path) -> list[dict] | None:
    if not whisper_path.exists():
        return None
    try:
        with whisper_path.open(encoding="utf-8") as f:
            return json.load(f).get("segments", [])
    except Exception:
        return None


# ── protocol loading ─────────────────────────────────────────────────────────

def load_protocol(protocol_path: Path) -> pd.DataFrame:
    """Load ASVspoof5 track-1 TSV.

   Expected column order (0-based):
        0  SPEAKER_ID
        1  FLAC_FILE_NAME   ← used as 'utt_id'
        2  SPEAKER_GENDER
        3  CODEC
        4  CODEC_Q
        5  CODEC_SEED
        6  ATTACK_TAG
        7  ATTACK_LABEL     ← used as 'attack'
        8  KEY              ← bonafide / spoof  (used as 'label')
        9  TMP
    """   

    rows = []
    with protocol_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 9:
                continue
            # Strip extension if any (some protocols have .flac suffix)
            utt_id = Path(parts[1]).stem
            rows.append({
                "speaker_id": parts[0],
                "utt_id":     utt_id,     # FLAC_FILE_NAME 
                "gender":     parts[2],
                "codec":      parts[3],
                "attack":     parts[7],   # ATTACK_LABEL
                "label":      parts[8],   # KEY (bonafide/spoof)
            })
    df = pd.DataFrame(rows)
    print(f"  Protocol: {len(df)} entries, "
          f"{df['attack'].nunique()} attacks, "
          f"genders={sorted(df['gender'].dropna().unique().tolist())}")
    return df


# ── data loading ─────────────────────────────────────────────────────────────

def _load_one_utterance(
    utt_dir: Path,
    proto_index_dict: dict,
    sets: list[str],
) -> dict | None:
    """Load one utterance directory. Returns a row-dict or None to skip."""
    utt_id = utt_dir.name

    # Set-prefix filter — accept D_ / E_ prefixes
    pfx = utt_id[0].upper()
    if pfx not in [s.upper() for s in sets]:
        return None

    # Required files
    cam_sp_path  = utt_dir / "cam_spoof.npy"
    cam_bf_path  = utt_dir / "cam_bonafide.npy"
    tsec_path    = utt_dir / "cam_times_sec.npy"
    phonemes_path = utt_dir / "phonemes.json"
    if not (cam_sp_path.exists() and cam_bf_path.exists()
            and tsec_path.exists() and phonemes_path.exists()):
        return None

    try:
        cam_sp    = np.load(str(cam_sp_path))
        cam_bf    = np.load(str(cam_bf_path))
        tsec      = np.load(str(tsec_path))
        phoneme_ts = _load_phoneme_ts(phonemes_path)
    except Exception:
        return None

    if cam_sp.size == 0 or tsec.size == 0:
        return None

    # Protocol metadata
    meta = proto_index_dict.get(utt_id)
    if meta:
        attack, speaker_id, gender, codec, label = (
            meta["attack"], meta["speaker_id"], meta["gender"],
            meta["codec"],  meta["label"],
        )
    else:
        attack = speaker_id = gender = codec = label = "unknown"

    # Diagnostics JSON
    prob_spoof = pred_label = logit_margin = np.nan
    pred_label = "unknown"
    diag_path = utt_dir / "gradcam_diagnostics.json"
    if diag_path.exists():
        try:
            diag = json.loads(diag_path.read_text())
            prob_spoof    = float(diag.get("prob_spoof", np.nan))
            pred_label    = str(diag.get("predicted_label", "unknown"))
            logit_margin  = float(diag.get("logit_margin_bf_minus_sp", np.nan))
        except Exception:
            pass

    # Phoneme scores: mean CAM per aligned segment, then averaged over the
    # occurrences of each phoneme (frequency normalization). Computed from the
    # saved CAMs and alignments, over the whole utterance and all phonemes.
    phoneme_scores_sp = _phoneme_scores(cam_sp, tsec, phoneme_ts)
    phoneme_scores_bf = _phoneme_scores(cam_bf, tsec, phoneme_ts)

    # ── Temporal: peak location ──
    dur = float(tsec[-1]) if tsec.size > 0 else 1.0
    dur = dur if dur > 0 else 1.0

    peak_sp_idx  = int(np.argmax(cam_sp))
    peak_sp_t    = float(tsec[peak_sp_idx])
    peak_sp_norm = peak_sp_t / dur
    peak_sp_val  = float(cam_sp[peak_sp_idx])

    peak_bf_idx  = int(np.argmax(cam_bf))
    peak_bf_t    = float(tsec[peak_bf_idx])
    peak_bf_norm = peak_bf_t / dur
    peak_bf_val  = float(cam_bf[peak_bf_idx])

    def _zone(p: float) -> str:
        return "early" if p < 0.20 else ("late" if p > 0.80 else "mid")

    # ── Silence fraction (all silence tokens) ──
    sil_frac_sp = _cam_frac_on_silence(cam_sp, tsec, phoneme_ts)
    sil_frac_bf = _cam_frac_on_silence(cam_bf, tsec, phoneme_ts)

    # ── Voicing fractions (excluding silence frames) ──
    voiced_cam = unvoiced_cam = 0.0
    for i, t in enumerate(tsec):
        ph = _phoneme_at_time(float(t), phoneme_ts)
        v = _voice_feature(ph)
        if v == "voiced":
            voiced_cam  += float(cam_sp[i])
        elif v == "unvoiced":
            unvoiced_cam += float(cam_sp[i])
    total_vu = voiced_cam + unvoiced_cam
    voiced_frac_sp   = voiced_cam   / total_vu if total_vu > 0 else 0.0
    unvoiced_frac_sp = unvoiced_cam / total_vu if total_vu > 0 else 0.0

    # Bonafide voicing fractions
    voiced_cam_bf = unvoiced_cam_bf = 0.0
    for i, t in enumerate(tsec):
        ph = _phoneme_at_time(float(t), phoneme_ts)
        v = _voice_feature(ph)
        if v == "voiced":
            voiced_cam_bf  += float(cam_bf[i])
        elif v == "unvoiced":
            unvoiced_cam_bf += float(cam_bf[i])
    total_vu_bf = voiced_cam_bf + unvoiced_cam_bf
    voiced_frac_bf   = voiced_cam_bf   / total_vu_bf if total_vu_bf > 0 else 0.0
    unvoiced_frac_bf = unvoiced_cam_bf / total_vu_bf if total_vu_bf > 0 else 0.0

    # ── Context at peak ──
    prev_ph, peak_ph, next_ph         = _neighbour_phonemes(peak_sp_t, phoneme_ts)
    prev_ph_bf, peak_ph_bf, next_ph_bf = _neighbour_phonemes(peak_bf_t, phoneme_ts)

    # ── Boundary proximity for the peak phoneme ──
    boundary_data: dict | None = None
    if peak_ph is not None:
        for ph_info in phoneme_ts:
            s_ms = ph_info.get("start_ms", 0)
            e_ms = ph_info.get("end_ms", 0)
            ph_label = ph_info.get("ipa_label") or ph_info.get("phoneme_label")
            if ph_label == peak_ph and s_ms / 1000.0 <= peak_sp_t <= e_ms / 1000.0:
                s_ms = ph_info.get("start_ms", 0)
                e_ms = ph_info.get("end_ms", 0)
                dur_ms = e_ms - s_ms
                peak_ms = peak_sp_t * 1000.0
                thr = dur_ms * 0.2
                dist_start = peak_ms - s_ms
                dist_end   = e_ms - peak_ms
                boundary_data = {
                    "is_phoneme_boundary":    bool(dist_start < thr or dist_end < thr),
                    "distance_from_start_ms": float(dist_start),
                    "distance_from_end_ms":   float(dist_end),
                    "phoneme_duration_ms":    float(dur_ms),
                }
                break

    # Bonafide boundary data
    boundary_data_bf: dict | None = None
    if peak_ph_bf is not None:
        for ph_info in phoneme_ts:
            s_ms = ph_info.get("start_ms", 0)
            e_ms = ph_info.get("end_ms", 0)
            ph_label = ph_info.get("ipa_label") or ph_info.get("phoneme_label")
            if ph_label == peak_ph_bf and s_ms / 1000.0 <= peak_bf_t <= e_ms / 1000.0:
                dur_ms    = e_ms - s_ms
                peak_ms   = peak_bf_t * 1000.0
                thr       = dur_ms * 0.2
                dist_start = peak_ms - s_ms
                dist_end   = e_ms - peak_ms
                boundary_data_bf = {
                    "is_phoneme_boundary_bf":    bool(dist_start < thr or dist_end < thr),
                    "distance_from_start_ms_bf": float(dist_start),
                    "distance_from_end_ms_bf":   float(dist_end),
                    "phoneme_duration_ms_bf":    float(dur_ms),
                }
                break

    return {
        "utt_id":          utt_id,
        "attack":          attack,
        "speaker_id":      speaker_id,
        "gender":          gender,
        "codec":           codec,
        "label":           label,
        "prob_spoof":      prob_spoof,
        "pred_label":      pred_label,
        "logit_margin":    logit_margin,
        "peak_sp":         peak_sp_val,
        "peak_sp_norm":    peak_sp_norm,
        "peak_sp_t_sec":   peak_sp_t,
        "peak_bf":         peak_bf_val,
        "peak_bf_norm":    peak_bf_norm,
        "peak_bf_t_sec":   peak_bf_t,
        "dur_sec":         dur,
        "peak_sp_zone":    _zone(peak_sp_norm),
        "peak_bf_zone":    _zone(peak_bf_norm),
        "sil_frac_sp":     sil_frac_sp,
        "sil_frac_bf":     sil_frac_bf,
        "voiced_frac_sp":  voiced_frac_sp,
        "unvoiced_frac_sp": unvoiced_frac_sp,
        "peak_phoneme":    peak_ph,
        "prev_phoneme":    prev_ph,
        "next_phoneme":    next_ph,
        "peak_bf_phoneme": peak_ph_bf,
        "prev_bf_phoneme": prev_ph_bf,
        "next_bf_phoneme": next_ph_bf,
        "phoneme_scores_sp":   phoneme_scores_sp,
        "phoneme_scores_bf":   phoneme_scores_bf,
        # Spoof boundary fields (None if not computable)
        "is_phoneme_boundary":    boundary_data["is_phoneme_boundary"]    if boundary_data else None,
        "distance_from_start_ms": boundary_data["distance_from_start_ms"] if boundary_data else None,
        "distance_from_end_ms":   boundary_data["distance_from_end_ms"]   if boundary_data else None,
        "phoneme_duration_ms":    boundary_data["phoneme_duration_ms"]    if boundary_data else None,
        # Bonafide boundary fields (None if not computable)
        "is_phoneme_boundary_bf":    boundary_data_bf["is_phoneme_boundary_bf"]    if boundary_data_bf else None,
        "distance_from_start_ms_bf": boundary_data_bf["distance_from_start_ms_bf"] if boundary_data_bf else None,
        "distance_from_end_ms_bf":   boundary_data_bf["distance_from_end_ms_bf"]   if boundary_data_bf else None,
        "phoneme_duration_ms_bf":    boundary_data_bf["phoneme_duration_ms_bf"]    if boundary_data_bf else None,
    }

# ── parallel data loading ────────────────────────────────────────────────────

def load_all_utterances(
    explain_root: Path,
    protocol: pd.DataFrame,
    sets: list[str],
    n_workers: int = 8,
) -> pd.DataFrame:
    """Walk explain_root in parallel and load all available features per utterance."""
    proto_dict: dict[str, dict] = protocol.set_index("utt_id").to_dict(orient="index")

    utt_dirs = [d for d in sorted(explain_root.iterdir()) if d.is_dir()]
    print(f"  Found {len(utt_dirs)} candidate utterance directories")

    rows: list[dict] = []

    print("Creating worker pool...", flush=True)

    # Use ProcessPoolExecutor for I/O + NumPy work; fall back to serial on error
    try:
        
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            print("Submitting futures...", flush=True)

            for i, result in enumerate(
                pool.map(
                    _load_one_utterance,
                    utt_dirs,
                    repeat(proto_dict),
                    repeat(sets),
                    chunksize=100,
                ),
                1,
            ):

                if result is not None:
                    rows.append(result)

                if i % 1000 == 0:
                    print(
                        f"Processed {i:,}/{len(utt_dirs):,}",
                        flush=True,
                    )
                    
    except Exception as exc:
        warnings.warn(f"Parallel loading failed ({exc}), falling back to serial.")
        for d in utt_dirs:
            result = _load_one_utterance(d, proto_dict, sets)
            if result is not None:
                rows.append(result)

    return pd.DataFrame(rows)


# ── shared pairwise-MW helper ─────────────────────────────────────────────────

def _pairwise_mw(
    sub: pd.DataFrame,
    group_col: str,
    value_col: str,
    min_n: int = 3,
) -> pd.DataFrame:
    """All pairwise Mann-Whitney U tests with BH correction.

    Returns a DataFrame with columns:
        group1, group2, u_stat, rank_biserial,
        median_diff_g1_minus_g2, p_raw, p_adj_bh
    """
    groups = sorted(sub[group_col].unique())
    pair_rows: list[dict] = []
    for g1_lbl, g2_lbl in combinations(groups, 2):
        g1 = sub.loc[sub[group_col] == g1_lbl, value_col].dropna().values
        g2 = sub.loc[sub[group_col] == g2_lbl, value_col].dropna().values
        if len(g1) < min_n or len(g2) < min_n:
            continue
        try:
            u_stat, p_raw, rbc = _mw_rank_biserial(g1, g2)
        except Exception:
            u_stat, p_raw, rbc = np.nan, np.nan, np.nan
        pair_rows.append({
            "group1": g1_lbl,
            "group2": g2_lbl,
            "u_stat": u_stat,
            "rank_biserial": rbc,
            "median_diff_g1_minus_g2": float(np.median(g1) - np.median(g2)),
            "p_raw": p_raw,
        })
    _apply_bh_to_rows(pair_rows)
    return pd.DataFrame(pair_rows)


# ── Analysis 1: phoneme importance by attack ─────────────────────────────────

def analyze_phoneme_importance(
    df: pd.DataFrame,
    out_dir: Path,
    top_n: int = 25,
    min_utts: int = 1000,
    dataset_label: str = "dataset",
) -> None:
    """Kruskal-Wallis + pairwise tests for each phoneme's spoof-cam score."""
    out_dir.mkdir(parents=True, exist_ok=True)

    long = _long_phoneme_scores(df)
    if long.empty:
        print("  [phoneme importance] No phoneme scores found — skipping.")
        return

    # Top-N phonemes with the highest frequency-normalized spoof-CAM score.
    # Phonemes seen in fewer than `min_utts` utterances are left out.
    ph_stats = long.groupby("phoneme")["score_sp"].agg(["mean", "count"])
    top_phonemes = (
        ph_stats[ph_stats["count"] >= min_utts]["mean"]
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )
    long = long[long["phoneme"].isin(top_phonemes)].copy()
    attacks = sorted(long["attack"].unique())

    # ── Kruskal-Wallis per phoneme (spoof-CAM) ──
    print(f"  [phoneme importance] KW for {len(top_phonemes)} phonemes ...")
    kw_rows: list[dict] = []
    for ph in top_phonemes:
        grp = long[long["phoneme"] == ph]
        groups = [grp.loc[grp["attack"] == a, "score_sp"].dropna().values for a in attacks]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) < 2:
            continue
        n_total = int(sum(len(g) for g in groups))
        try:
            stat, p = kruskal(*groups)
        except Exception:
            stat, p = np.nan, np.nan
        kw_rows.append({
            "phoneme": ph, "kw_stat": stat, "p_raw": p,
            "n_attacks": len(groups), "n_total": n_total,
            "epsilon_sq": _kw_epsilon_squared(float(stat), n_total, len(groups)),
        })
    kw_df = pd.DataFrame(kw_rows)
    if not kw_df.empty:
        kw_df    = _apply_bh_to_dataframe(kw_df)
        kw_df = kw_df.sort_values("epsilon_sq", ascending=False)
        kw_df.to_csv(out_dir / "phoneme_kw_test.csv", index=False)
        sig = kw_df[kw_df["p_adj_bh"] < 0.05]["phoneme"].tolist()
        print(f"  [phoneme importance] Significant phonemes (BH p<0.05): {sig[:20]}")

    # ── Pairwise MW for significant phonemes (spoof-CAM) ──
    if not kw_df.empty:
        sig_phs = kw_df[kw_df["p_adj_bh"] < 0.05]["phoneme"].head(15).tolist()
        print(f"  [phoneme importance] Pairwise MW for {len(sig_phs)} significant phonemes ...")
        pw_rows: list[dict] = []
        for ph in sig_phs:
            grp = long[long["phoneme"] == ph]
            for a1, a2 in combinations(attacks, 2):
                g1 = grp.loc[grp["attack"] == a1, "score_sp"].dropna().values
                g2 = grp.loc[grp["attack"] == a2, "score_sp"].dropna().values
                if len(g1) < 2 or len(g2) < 2:
                    continue
                try:
                    u_stat, p, rbc = _mw_rank_biserial(g1, g2)
                except Exception:
                    u_stat, p, rbc = np.nan, np.nan, np.nan
                pw_rows.append({
                    "phoneme": ph, "attack1": a1, "attack2": a2,
                    "u_stat": u_stat, "rank_biserial": rbc,
                    "median_diff_attack1_minus_attack2": float(np.median(g1) - np.median(g2)),
                    "p_raw": p,
                })
        if pw_rows:
            _apply_bh_to_rows(pw_rows)
            pw_df = pd.DataFrame(pw_rows)
            pw_df.to_csv(out_dir / "phoneme_pairwise_mw.csv", index=False)
            pw_df[pw_df["p_adj_bh"] < 0.05].to_csv(
                out_dir / "phoneme_pairwise_mw_significant.csv", index=False)

    # ── Same for bonafide-CAM ──
    kw_rows_bf: list[dict] = []
    for ph in top_phonemes:
        grp = long[long["phoneme"] == ph]
        groups = [grp.loc[grp["attack"] == a, "score_bf"].dropna().values for a in attacks]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) < 2:
            continue
        n_total = int(sum(len(g) for g in groups))
        try:
            stat, p = kruskal(*groups)
        except Exception:
            stat, p = np.nan, np.nan
        kw_rows_bf.append({
            "phoneme": ph, "kw_stat": stat, "p_raw": p,
            "n_attacks": len(groups), "n_total": n_total,
            "epsilon_sq": _kw_epsilon_squared(float(stat), n_total, len(groups)),
        })
    kw_df_bf = pd.DataFrame(kw_rows_bf)
    if not kw_df_bf.empty:
        kw_df_bf    = _apply_bh_to_dataframe(kw_df_bf)
        kw_df_bf = kw_df_bf.sort_values("epsilon_sq", ascending=False)
        kw_df_bf.to_csv(out_dir / "phoneme_bf_kw_test.csv", index=False)

        sig_phs_bf = kw_df_bf[kw_df_bf["p_adj_bh"] < 0.05]["phoneme"].head(15).tolist()
        pw_rows_bf: list[dict] = []
        for ph in sig_phs_bf:
            grp = long[long["phoneme"] == ph]
            for a1, a2 in combinations(attacks, 2):
                g1 = grp.loc[grp["attack"] == a1, "score_bf"].dropna().values
                g2 = grp.loc[grp["attack"] == a2, "score_bf"].dropna().values
                if len(g1) < 2 or len(g2) < 2:
                    continue
                try:
                    u_stat, p, rbc = _mw_rank_biserial(g1, g2)
                except Exception:
                    u_stat, p, rbc = np.nan, np.nan, np.nan
                pw_rows_bf.append({
                    "phoneme": ph, "attack1": a1, "attack2": a2,
                    "u_stat": u_stat, "rank_biserial": rbc,
                    "median_diff_attack1_minus_attack2": float(np.median(g1) - np.median(g2)),
                    "p_raw": p,
                })
        if pw_rows_bf:
            _apply_bh_to_rows(pw_rows_bf)
            pw_df_bf = pd.DataFrame(pw_rows_bf)
            pw_df_bf.to_csv(out_dir / "phoneme_bf_pairwise_mw.csv", index=False)
            pw_df_bf[pw_df_bf["p_adj_bh"] < 0.05].to_csv(
                out_dir / "phoneme_bf_pairwise_mw_significant.csv", index=False)

    # ── Discriminative power: Cohen's d between spoof- and bonafide-CAM ──
    disc_rows: list[dict] = []
    for ph in top_phonemes:
        grp = long[long["phoneme"] == ph]
        sp_scores = grp["score_sp"].dropna().values
        bf_scores = grp["score_bf"].dropna().values
        if len(sp_scores) >= 3 and len(bf_scores) >= 3:
            disc_rows.append({
                "phoneme":        ph,
                "mean_spoof_cam":    float(np.mean(sp_scores)),
                "mean_bonafide_cam": float(np.mean(bf_scores)),
                "cohens_d":          _cohen_d(sp_scores, bf_scores),
                "n_spoof":           len(sp_scores),
                "n_bonafide":        len(bf_scores),
            })
    if disc_rows:
        disc_df = pd.DataFrame(disc_rows).sort_values("cohens_d", key=abs, ascending=False)
        disc_df.to_csv(out_dir / "phoneme_discriminative_power.csv", index=False)

    # ── Heatmaps ──
    for score_col, cmap, fname, cbar in [
        ("score_sp", "YlOrRd", "phoneme_importance_heatmap.png", "Median spoof-CAM score"),
        ("score_bf", "YlGnBu", "phoneme_importance_bf_heatmap.png", "Median bonafide-CAM score"),
    ]:
        pivot = (
            long.groupby(["phoneme", "attack"])[score_col]
            .median().unstack("attack").reindex(index=top_phonemes).fillna(0.0)
        )
        if pivot.empty:
            continue
        fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6), max(6, len(top_phonemes) * 0.35)))
        _plot_heatmap(ax, pivot, cmap=cmap, cbar_label=cbar)
        ax.set_title(f"Phoneme {score_col.split('_')[1]}-CAM importance per attack ({dataset_label})")
        ax.set_xlabel("Attack")
        ax.set_ylabel("Phoneme")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=160)
        plt.close(fig)

    # ── Frequency-normalised lift ──
    freq = long.groupby(["attack", "phoneme"]).size().reset_index(name="count_attack")
    total_attack = freq.groupby("attack")["count_attack"].sum().rename("attack_total")
    total_ph     = freq.groupby("phoneme")["count_attack"].sum().rename("count_global")
    total_all    = float(freq["count_attack"].sum())
    freq = (freq
            .merge(total_attack, on="attack", how="left")
            .merge(total_ph,     on="phoneme", how="left"))
    freq["p_attack"] = freq["count_attack"] / freq["attack_total"].clip(lower=1)
    freq["p_global"] = freq["count_global"] / max(total_all, 1.0)
    freq["lift"]     = freq["p_attack"] / freq["p_global"].clip(lower=1e-12)
    freq["log2_lift"] = np.log2(freq["lift"].clip(lower=1e-12))
    freq.to_csv(out_dir / "phoneme_frequency_normalized_lift.csv", index=False)

    top_lift_ph = (
        freq.assign(abs_log2=lambda x: x["log2_lift"].abs())
        .groupby("phoneme", as_index=False)["abs_log2"].max()
        .sort_values("abs_log2", ascending=False)
        .head(top_n)["phoneme"].tolist()
    )
    if top_lift_ph:
        heat_lift = (
            freq[freq["phoneme"].isin(top_lift_ph)]
            .pivot(index="phoneme", columns="attack", values="log2_lift")
            .reindex(index=top_lift_ph).fillna(0.0)
        )
        fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6), max(6, len(top_lift_ph) * 0.35)))
        _plot_heatmap(ax, heat_lift, cmap="coolwarm", cbar_label="log2 lift vs global frequency")
        ax.set_title("Phoneme frequency-normalised enrichment by attack")
        ax.set_xlabel("Attack")
        ax.set_ylabel("Phoneme")
        fig.tight_layout()
        fig.savefig(out_dir / "phoneme_frequency_normalized_heatmap.png", dpi=160)
        plt.close(fig)

    print(f"  [phoneme importance] Outputs saved to {out_dir}")

# ── Analysis 2: boundary effects ─────────────────────────────────────────────

def analyze_boundary_effects(df: pd.DataFrame, out_dir: Path) -> None:
    """Spoof-CAM scores at phoneme boundaries vs. phoneme interior."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cs = CHART_STYLE

    sub = df[df["is_phoneme_boundary"].notna() & (df["attack"] != "unknown")].copy()
    if sub.empty:
        print("  [boundary] No phoneme boundary data — skipping.")
        return

    sub["dist_to_nearest_ms"] = np.minimum(
        sub["distance_from_start_ms"].fillna(np.inf),
        sub["distance_from_end_ms"].fillna(np.inf),
    )
    sub["relative_peak_pos"] = (
        sub["distance_from_start_ms"] / sub["phoneme_duration_ms"].clip(lower=1)
    )

    has_bf_boundary = "distance_from_start_ms_bf" in sub.columns
    if has_bf_boundary:
        sub["dist_to_nearest_ms_bf"] = np.minimum(
            sub["distance_from_start_ms_bf"].fillna(np.inf),
            sub["distance_from_end_ms_bf"].fillna(np.inf),
        )

    sub.to_csv(out_dir / "phoneme_boundary_analysis.csv", index=False)
    attacks = sorted(sub["attack"].unique())

    boundary_test_rows: list[dict] = []
    for attack in attacks:
        g_bd = sub.loc[(sub["attack"] == attack) &  sub["is_phoneme_boundary"].astype(bool), "dist_to_nearest_ms"].values
        g_wi = sub.loc[(sub["attack"] == attack) & ~sub["is_phoneme_boundary"].astype(bool), "dist_to_nearest_ms"].values
        if len(g_bd) >= 3 and len(g_wi) >= 3:
            _, p_val = mannwhitneyu(g_bd, g_wi, alternative="two-sided")
            boundary_test_rows.append({
                "attack": attack,
                "boundary_median_dist_ms": float(np.median(g_bd)), "boundary_n": len(g_bd),
                "within_median_dist_ms":   float(np.median(g_wi)), "within_n":   len(g_wi),
                "p_raw": p_val,
            })
    if boundary_test_rows:
        _apply_bh_to_rows(boundary_test_rows)
        bt_df = pd.DataFrame(boundary_test_rows)
        bt_df.to_csv(out_dir / "boundary_tests_by_attack.csv", index=False)
        sig = [r for r in boundary_test_rows if r.get("p_adj_bh", 1.0) < 0.05]
        print(f"  [boundary] Significant boundary vs within-phoneme tests (BH p<0.05): "
              f"{[r['attack'] for r in sig]}")
        for r in boundary_test_rows:
            print(f"  [boundary] {r['attack']}: boundary_med={r['boundary_median_dist_ms']:.1f}ms "
                  f"(n={r['boundary_n']}), within_med={r['within_median_dist_ms']:.1f}ms "
                  f"(n={r['within_n']}), p_raw={r['p_raw']:.4g}, p_adj_bh={r['p_adj_bh']:.4g}")

    # Panel A: distance to nearest boundary
    fig, ax1 = plt.subplots(figsize=(9, 6))
    sp_dists = sub["dist_to_nearest_ms"].dropna().values
    sp_clipped = sp_dists[sp_dists <= 1000]
    ax1.hist(sp_clipped, bins=50, alpha=cs["hist_alpha"], color=cs["color_spoof"],
             label="Spoof CAM peak", density=True)
    if has_bf_boundary:
        bf_dists = sub["dist_to_nearest_ms_bf"].dropna().values
        bf_clipped = bf_dists[bf_dists <= 1000]
        ax1.hist(bf_clipped, bins=50, alpha=cs["hist_alpha"], color=cs["color_bonafide"],
                 label="Bonafide CAM peak", density=True)
    ax1.set_xlim(0, max(sp_clipped.max(), 1) * 1.02)  # trim to actual data extent
    ax1.set_xlabel("Distance to nearest phoneme boundary (ms)", fontsize=cs["label_fontsize"])
    ax1.set_ylabel("Density", fontsize=cs["label_fontsize"])
    ax1.set_title("CAM peak distance to phoneme boundary", fontsize=cs["title_fontsize"])
    ax1.tick_params(labelsize=cs["tick_fontsize"])
    ax1.legend(fontsize=cs["legend_fontsize"])
    ax1.grid(axis="y", alpha=cs["grid_alpha"])
    fig.tight_layout()
    fig.savefig(out_dir / "boundary_distance_hist.png", dpi=cs["dpi"], bbox_inches="tight")
    plt.close(fig)

    # Panel B: relative position within phoneme — trimmed, no wasted margin
    fig, ax2 = plt.subplots(figsize=(9, 6))
    rel_pos = sub["relative_peak_pos"].dropna().values
    rel_pos = rel_pos[(rel_pos >= 0) & (rel_pos <= 1)]

    n_bins = 40
    bin_edges = np.linspace(0, 1, n_bins + 1)

    # Convert to % of peaks per bin instead of density — far more intuitive
    counts_sp, _ = np.histogram(rel_pos, bins=bin_edges)
    pct_sp = counts_sp / counts_sp.sum() * 100

    ax2.bar(bin_edges[:-1], pct_sp, width=np.diff(bin_edges), align="edge",
            alpha=0.7, color=cs["color_spoof"], label="Spoof")

    has_bf_rel = has_bf_boundary and "distance_from_start_ms_bf" in sub.columns
    if has_bf_rel:
        rel_pos_bf = (sub["distance_from_start_ms_bf"] / sub["phoneme_duration_ms_bf"].clip(lower=1)).dropna().values
        rel_pos_bf = rel_pos_bf[(rel_pos_bf >= 0) & (rel_pos_bf <= 1)]
        counts_bf, _ = np.histogram(rel_pos_bf, bins=bin_edges)
        pct_bf = counts_bf / counts_bf.sum() * 100
        ax2.bar(bin_edges[:-1], pct_bf, width=np.diff(bin_edges), align="edge",
                alpha=cs["hist_alpha"], color=cs["color_bonafide"], label="Bonafide")

    ax2.axvline(0.2, color="black", ls="--", lw=1.5, label="20% boundary zone")
    ax2.axvline(0.8, color="black", ls="--", lw=1.5)

    # Tighten y-axis to the actual data range instead of starting at 0
    all_pct = np.concatenate([pct_sp, pct_bf]) if has_bf_rel else pct_sp
    y_lo, y_hi = all_pct.min(), all_pct.max()
    pad = (y_hi - y_lo) * 0.15 if y_hi > y_lo else y_hi * 0.1
    ax2.set_ylim(max(0, y_lo - pad), y_hi + pad)

    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Relative Position within Phone (0=start, 1=end)", fontsize=cs["label_fontsize"])
    ax2.set_ylabel("Percentage of CAM Peaks", fontsize=cs["label_fontsize"])
    ax2.set_title("Where within the Phone Does the CAM Peak Fall?",
                 fontsize=cs["title_fontsize"])
    ax2.tick_params(labelsize=cs["tick_fontsize"])
    ax2.legend(fontsize=cs["legend_fontsize"], loc="upper left")
    ax2.grid(axis="y", alpha=cs["grid_alpha"])
    fig.tight_layout()
    fig.savefig(out_dir / "boundary_relative_position_hist.png", dpi=cs["dpi"], bbox_inches="tight")
    plt.close(fig)

    # Panel C: boundary vs within-phoneme distance comparison
    fig, ax3 = plt.subplots(figsize=(9, 6))
    bd_dists = sub[sub["is_phoneme_boundary"].astype(bool)]["dist_to_nearest_ms"].values
    wi_dists = sub[~sub["is_phoneme_boundary"].astype(bool)]["dist_to_nearest_ms"].values
    bd_c = bd_dists[bd_dists <= 1000]
    wi_c = wi_dists[wi_dists <= 1000]
    thresh = sub["phoneme_duration_ms"].median() * 0.2
    ax3.hist(bd_c, bins=30, alpha=0.7, color=cs["color_boundary"],
             label=f"Boundary (n={len(bd_c)})", density=True)
    ax3.hist(wi_c, bins=30, alpha=0.7, color=cs["color_within"],
             label=f"Within-phoneme (n={len(wi_c)})", density=True)
    ax3.axvline(thresh, color="black", ls="--", lw=1.5, label=f"20% threshold ({thresh:.0f} ms)")
    ax3.set_xlim(0, max(bd_c.max() if len(bd_c) else 0, wi_c.max() if len(wi_c) else 0, 1) * 1.02)
    ax3.set_xlabel("Distance to nearest boundary (ms)", fontsize=cs["label_fontsize"])
    ax3.set_ylabel("Density", fontsize=cs["label_fontsize"])
    ax3.set_title("Boundary vs. within-phoneme distance distribution",
                 fontsize=cs["title_fontsize"])
    ax3.tick_params(labelsize=cs["tick_fontsize"])
    ax3.legend(fontsize=cs["legend_fontsize"])
    ax3.grid(axis="y", alpha=cs["grid_alpha"])
    fig.tight_layout()
    fig.savefig(out_dir / "boundary_within_vs_boundary_hist.png", dpi=cs["dpi"], bbox_inches="tight")
    plt.close(fig)

    # Panel D: frequency of boundary vs within-phoneme peaks by attack
    fig, ax4 = plt.subplots(figsize=(max(8, len(sub['attack'].unique()) * 0.7), 6))
    freq_counts = sub.groupby("attack")["is_phoneme_boundary"].apply(
        lambda x: pd.Series({"boundary": int(x.astype(bool).sum()),
                              "within": int((~x.astype(bool)).sum())})
    ).unstack(fill_value=0)
    x_pos = np.arange(len(freq_counts))
    w = 0.35
    ax4.bar(x_pos - w/2, freq_counts["boundary"], w, label="Boundary peaks", color=cs["color_boundary"])
    ax4.bar(x_pos + w/2, freq_counts["within"], w, label="Within-phoneme peaks", color=cs["color_within"])
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(freq_counts.index, rotation=45, ha="right", fontsize=cs["tick_fontsize"])
    ax4.set_ylabel("Count of CAM peaks", fontsize=cs["label_fontsize"])
    ax4.set_title("Boundary vs. within-phoneme peak frequency by attack", fontsize=cs["title_fontsize"])
    ax4.tick_params(axis="y", labelsize=cs["tick_fontsize"])
    ax4.legend(fontsize=cs["legend_fontsize"])
    ax4.grid(axis="y", alpha=cs["grid_alpha"])
    fig.tight_layout()
    fig.savefig(out_dir / "boundary_peak_frequency_by_attack.png", dpi=cs["dpi"], bbox_inches="tight")
    plt.close(fig)

    # Spoof-CAM vs bona fide-CAM peaks: boundary share and distance (non-circular:
    # groups are defined by CAM type, not by the distance itself)
    if has_bf_boundary and "is_phoneme_boundary_bf" in sub.columns:
        cmp = sub[sub["is_phoneme_boundary_bf"].notna()]
        rows = []
        for cam, bcol, dcol in [
            ("spoof",    "is_phoneme_boundary",    "dist_to_nearest_ms"),
            ("bonafide", "is_phoneme_boundary_bf", "dist_to_nearest_ms_bf"),
        ]:
            rows.append({"cam_type": cam, "n": len(cmp),
                         "boundary_fraction": float(cmp[bcol].astype(bool).mean()),
                         "median_dist_ms": float(cmp[dcol].median())})
        pd.DataFrame(rows).to_csv(out_dir / "boundary_by_cam_type.csv", index=False)

    pw_df = _pairwise_mw(sub, "attack", "dist_to_nearest_ms")
    if not pw_df.empty:
        pw_df.to_csv(out_dir / "boundary_dist_pairwise_mw.csv", index=False)
        n_sig = (pw_df["p_adj_bh"] < 0.05).sum()
        print(f"  [boundary] {n_sig}/{len(pw_df)} attack pairs significantly differ "
              f"in dist-to-boundary (BH p<0.05)")

    print(f"  [boundary] Outputs saved to {out_dir}")


# ── Analysis 3: voicing effects ───────────────────────────────────────────────

def analyze_voicing_effects(df: pd.DataFrame, out_dir: Path) -> None:
    """Spoof-CAM scores at voiced vs. unvoiced peak phonemes, per attack."""
    out_dir.mkdir(parents=True, exist_ok=True)

    VOICING_COLORS = {
        "voiced":   "#3498DB",
        "unvoiced": "#E74C3C",
        "silence":  "#95A5A6",
    }

    def _build_voicing_df(
        src: pd.DataFrame, ph_col: str, peak_col: str, cam_label: str
    ) -> pd.DataFrame:
        rows = [
            {
                "utt_id":       r.utt_id,
                "attack":       r.attack,
                "peak_phoneme": getattr(r, ph_col),
                "voicing":      _voice_feature(getattr(r, ph_col)),
                "peak_cam":     getattr(r, peak_col),
                "cam_type":     cam_label,
            }
            for r in src.itertuples(index=False)
            if getattr(r, peak_col) is not None and getattr(r, ph_col) is not None
        ]
        vdf = pd.DataFrame(rows)
        vdf = vdf[vdf["attack"] != "unknown"].copy()
        return vdf[vdf["voicing"].isin(["voiced", "unvoiced", "silence"])].copy()

    base = df.copy()
    vdf_sp = _build_voicing_df(base, "peak_phoneme",    "peak_sp", "spoof")
    vdf_bf = _build_voicing_df(base, "peak_bf_phoneme", "peak_bf", "bonafide")

    for vdf, label in [(vdf_sp, "spoof"), (vdf_bf, "bonafide")]:
        vdf.to_csv(out_dir / f"voicing_analysis_{label}.csv", index=False)

    attacks = sorted(set(vdf_sp["attack"].unique()) | set(vdf_bf["attack"].unique()))

    # ── 2×2 figure: row 0 = spoof, row 1 = bonafide ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Voicing Analysis: Spoof (top) vs Bonafide (bottom) CAM Peaks", fontsize=13)

    for row_idx, (vdf, cam_label) in enumerate([(vdf_sp, "Spoof"), (vdf_bf, "Bonafide")]):
        if vdf.empty:
            continue

        # Plot 1: overall frequency of peaks by voicing (pie / bar across whole corpus)
        ax_left = axes[row_idx, 0]
        overall_counts = (vdf["voicing"].value_counts()
                          .reindex(["voiced", "unvoiced", "silence"], fill_value=0))
        overall_pct = overall_counts / overall_counts.sum() * 100
        bars = ax_left.bar(
            overall_counts.index, overall_counts.values,
            color=[VOICING_COLORS[v] for v in overall_counts.index],
        )
        ax_left.set_xlabel("Voicing Category")
        ax_left.set_ylabel(f"Count of {cam_label} CAM Peaks")
        ax_left.set_title(f"{cam_label}: Overall Voicing of CAM Peak Phoneme")
        for bar, pct in zip(bars, overall_pct):
            ax_left.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(overall_counts.values) * 0.01,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=10,
            )
        ax_left.grid(axis="y", alpha=0.3)

        # Plot 2: frequency of peaks by voicing × attack (stacked bar, normalized)
        ax_right = axes[row_idx, 1]
        vcount = (vdf.groupby(["attack", "voicing"]).size()
                  .unstack(fill_value=0)
                  .reindex(columns=["voiced", "unvoiced", "silence"], fill_value=0))
        vfrac = vcount.div(vcount.sum(axis=1), axis=0)
        vcount.to_csv(out_dir / f"voicing_peak_counts_by_attack_{cam_label.lower()}.csv")
        vfrac.to_csv(out_dir / f"voicing_peak_fractions_by_attack_{cam_label.lower()}.csv")

        bottom = np.zeros(len(vfrac))
        for cat in ["voiced", "unvoiced", "silence"]:
            if cat in vfrac.columns:
                ax_right.bar(
                    vfrac.index, vfrac[cat].values, bottom=bottom,
                    label=cat.capitalize(), color=VOICING_COLORS[cat],
                )
                bottom += vfrac[cat].values
        ax_right.set_xlabel("Attack")
        ax_right.set_ylabel("Fraction of CAM Peaks")
        ax_right.set_title(f"{cam_label}: Voicing Fraction by Attack")
        ax_right.legend(title="Voicing")
        ax_right.set_ylim(0, 1)
        plt.setp(ax_right.xaxis.get_majorticklabels(), rotation=45, ha="right")
        ax_right.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "voicing_effects_analysis.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Statistical tests per cam type
    for vdf, cam_label in [(vdf_sp, "spoof"), (vdf_bf, "bonafide")]:
        if vdf.empty:
            continue
        pair_rows: list[dict] = []
        for attack in attacks:
            g_v = vdf.loc[(vdf["attack"] == attack) & (vdf["voicing"] == "voiced"),   "peak_cam"].values
            g_u = vdf.loc[(vdf["attack"] == attack) & (vdf["voicing"] == "unvoiced"), "peak_cam"].values
            if len(g_v) >= 3 and len(g_u) >= 3:
                _, p_val = mannwhitneyu(g_v, g_u, alternative="two-sided")
                d = _cohen_d(g_v, g_u)
                print(f"  [voicing/{cam_label}] {attack}: voiced_med={np.median(g_v):.3f} (n={len(g_v)}), "
                      f"unvoiced_med={np.median(g_u):.3f} (n={len(g_u)}), p={p_val:.4g}, d={d:.3f}")
                pair_rows.append({
                    "attack": attack,
                    "voiced_median": float(np.median(g_v)), "voiced_n": len(g_v),
                    "unvoiced_median": float(np.median(g_u)), "unvoiced_n": len(g_u),
                    "p_value": p_val, "cohens_d": d,
                })
        if pair_rows:
            valid_ps = [r["p_value"] for r in pair_rows if not np.isnan(r["p_value"])]
            adj = _bh_correction(valid_ps)
            j = 0
            for r in pair_rows:
                if not np.isnan(r["p_value"]):
                    r["p_adj_bh"] = adj[j]; j += 1
                else:
                    r["p_adj_bh"] = np.nan
            pf = pd.DataFrame(pair_rows).sort_values("p_value")
            pf.to_csv(out_dir / f"voicing_tests_by_attack_{cam_label}.csv", index=False)
            pf[pf["p_adj_bh"] < 0.05].to_csv(
                out_dir / f"voicing_tests_significant_{cam_label}.csv", index=False)

    print(f"  [voicing] Outputs saved to {out_dir}")


# ── Analysis 4: discriminative phonemes ──────────────────────────────────────

def analyze_discriminative_phonemes(
    df: pd.DataFrame, out_dir: Path, speakers: list[str] | None = None,
) -> None:
    """Identify phonemes with strongest spoof vs. bonafide CAM discrimination."""
    out_dir.mkdir(parents=True, exist_ok=True)

    disc_df = _long_phoneme_scores(df).dropna(subset=["score_sp", "score_bf"])
    if disc_df.empty:
        print("  [discriminative] No data — skipping.")
        return
    disc_df["cam_diff"] = disc_df["score_sp"] - disc_df["score_bf"]

    # Overall ranking
    overall = (disc_df.groupby("phoneme")["cam_diff"]
               .agg(["median", "mean", "std", "count"])
               .rename(columns={"median": "cam_diff_median"})
               .sort_values("cam_diff_median", ascending=False))
    overall.to_csv(out_dir / "phoneme_discrimination_overall.csv")

    top_phs = overall.head(5).index.tolist()
    print("  [discriminative] Top 5 phonemes by spoof-bonafide CAM difference:")
    for i, ph in enumerate(top_phs, 1):
        print(f"    {i}. {ph}: median diff = {overall.loc[ph, 'cam_diff_median']:.3f}")

    # Ranking per attack
    attacks = sorted(disc_df["attack"].unique())
    attack_ranks: dict[str, list[str]] = {}
    for attack in attacks:
        sub_a = disc_df[disc_df["attack"] == attack]
        attack_ranks[attack] = (
            sub_a.groupby("phoneme")["cam_diff"].median()
            .sort_values(ascending=False).head(5).index.tolist()
        )

    if len(attacks) >= 2:
        # ── Dot/lollipop chart: one panel per top phoneme, attacks on y-axis ──
        top_phs_plot = overall.head(8).index.tolist()  # up to 8 phonemes
        n_ph = len(top_phs_plot)
        fig, axes = plt.subplots(
            1, n_ph,
            figsize=(max(4 * n_ph, 14), max(4, len(attacks) * 0.4 + 1)),
            sharey=True,
        )
        if n_ph == 1:
            axes = [axes]
        cmap_attacks = plt.cm.get_cmap("tab20", len(attacks))
        attack_colors = {a: cmap_attacks(i) for i, a in enumerate(attacks)}

        for ax, ph in zip(axes, top_phs_plot):
            ph_data = disc_df[disc_df["phoneme"] == ph]
            medians = (ph_data.groupby("attack")["cam_diff"]
                       .median().reindex(attacks).fillna(0.0))
            for i, (atk, val) in enumerate(medians.items()):
                color = attack_colors[atk]
                ax.plot([0, val], [i, i], color=color, lw=1.5, alpha=0.7)
                ax.scatter([val], [i], color=color, zorder=3, s=50)
            ax.axvline(0, color="black", lw=0.8, ls="--")
            ax.set_title(f"/{ph}/", fontsize=12, fontweight="bold")
            ax.set_xlabel("Median CAM diff\n(spoof − bonafide)", fontsize=8)
            ax.grid(axis="x", alpha=0.3)
            if ax is axes[0]:
                ax.set_yticks(range(len(attacks)))
                ax.set_yticklabels(attacks, fontsize=8)

        fig.suptitle("Discriminative Phoneme CAM Difference by Attack", fontsize=13, y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "phoneme_ranking_by_attack.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        # Also save a concise rank table
        rank_df = pd.DataFrame({
            atk: pd.Series(
                {ph: rank for rank, ph in enumerate(attack_ranks[atk], 1)}
            )
            for atk in attacks
        }).fillna(6)
        rank_df.to_csv(out_dir / "phoneme_ranking_by_attack.csv")

    # CAM-difference heatmap
    if top_phs:
        hmap = (disc_df[disc_df["phoneme"].isin(top_phs)]
                .groupby(["phoneme", "attack"])["cam_diff"].median()
                .unstack(fill_value=0).reindex(top_phs))
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(hmap.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
        ax.set_xticks(range(len(hmap.columns)))
        ax.set_yticks(range(len(hmap.index)))
        ax.set_xticklabels(hmap.columns, rotation=45, ha="right")
        ax.set_yticklabels(hmap.index)
        ax.set_title("Spoof−Bonafide CAM Difference by Phoneme and Attack")
        plt.colorbar(im, ax=ax, label="CAM Difference (spoof − bonafide)")
        fig.tight_layout()
        fig.savefig(out_dir / "phoneme_cam_difference_heatmap.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # ── Top-10 discriminative phonemes per speaker (Fig. 3) ──
    available = set(disc_df["speaker_id"].astype(str))
    top_speakers = [s for s in (speakers or []) if s in available]
    if not top_speakers:
        top_speakers = df["speaker_id"].value_counts().head(3).index.tolist()
    if len(top_speakers) >= 2:
        spk_rows: list[dict] = []
        for spk in top_speakers:
            spk_data = disc_df[disc_df["speaker_id"] == spk]
            ranked = (spk_data.groupby("phoneme")["cam_diff"].median()
                      .sort_values(ascending=False).head(10))
            for rank, (ph, val) in enumerate(ranked.items(), 1):
                spk_rows.append({"speaker_id": spk, "phoneme": ph, "rank": rank,
                                  "median_cam_diff": float(val)})
        spk_rank_df = pd.DataFrame(spk_rows)
        spk_rank_df.to_csv(out_dir / "phoneme_ranking_by_speaker.csv", index=False)


        _plot_speaker_ranking(spk_rank_df, out_dir / "phoneme_ranking_by_speaker.png")
        print(f"  [discriminative] Speaker-level rankings plot saved for {len(top_speakers)} speakers")

        # Heatmap: phoneme × speaker, value = rank (lower = more discriminative)
        spk_pivot = spk_rank_df.pivot(index="phoneme", columns="speaker_id", values="rank").fillna(11)
        fig, ax = plt.subplots(figsize=(max(8, len(top_speakers) * 0.8), max(6, len(spk_pivot) * 0.4)))
        _plot_heatmap(ax, spk_pivot, cmap="RdYlGn_r", cbar_label="Rank (1=most discriminative, 11=not in top 10)")
        ax.set_title("Top 10 Discriminative Phoneme Rankings by Speaker")
        ax.set_xlabel("Speaker ID")
        ax.set_ylabel("Phoneme")
        fig.tight_layout()
        fig.savefig(out_dir / "phoneme_ranking_by_speaker_heatmap.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"  [discriminative] Speaker-level rankings heatmap saved for {len(top_speakers)} speakers")

def _plot_speaker_ranking(spk_rank_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal grouped bar chart of top-10 discriminative phonemes per speaker."""
    cs = CHART_STYLE
    speakers = spk_rank_df["speaker_id"].unique().tolist()[:3] # limit to top 3 speakers
    spk_rank_df = spk_rank_df[spk_rank_df["speaker_id"].isin(speakers)].copy()

    spk_rank_df["category"] = spk_rank_df["phoneme"].map(_phonetic_category)
    categories = sorted(spk_rank_df["category"].unique())

    FIXED_CAT_COLORS = {
        "vowel":        "#3478B5",  
        "fricative":    "#F2A900",
        "stop":         "#B0B0B0",
        "nasal":        "#8C564B",
        "liquid_glide": "#5FBF63",
        "affricate":    "#9467BD",
        "cluster_mixed":"#E377C2",
        "unknown":      "#444444",
    }
    cat_color = {c: FIXED_CAT_COLORS.get(c, "#999999") for c in categories}

    n_speakers = len(speakers)

    fig, axes = plt.subplots(1, n_speakers, figsize=(2.6 * n_speakers, 4.2),
                              sharex=True)
    if n_speakers == 1:
        axes = [axes]

    for ax, spk in zip(axes, speakers):
        spk_data = spk_rank_df[spk_rank_df["speaker_id"] == spk].sort_values("rank")
        y_pos = np.arange(len(spk_data))
        colors = [cat_color[c] for c in spk_data["category"]]
        ax.barh(y_pos, spk_data["median_cam_diff"], color=colors,
                alpha=cs["bar_alpha"], height=0.65)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"/{p}/" for p in spk_data["phoneme"]],
                           fontsize=cs["tick_fontsize"])
        ax.invert_yaxis()  # rank 1 at top
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Speaker {spk}", fontsize=cs["label_fontsize"])
        ax.tick_params(axis="x", labelsize=cs["tick_fontsize"] - 1)
        ax.grid(axis="x", alpha=cs["grid_alpha"])
        ax.margins(y=0.06)
    
    fig.suptitle("Most Discriminative Phonemes by Speaker",
                     fontsize=cs["title_fontsize"], y=1.05)

    fig.supxlabel("Median CAM difference (spoof − bona fide)",
                  fontsize=cs["label_fontsize"], y=0.12)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cat_color[c]) for c in categories]
    fig.legend(handles, categories, title="Phonetic category",
               loc="upper center", bbox_to_anchor=(0.5, 1.0), 
               ncol=5, fontsize=cs["legend_fontsize"], 
               title_fontsize=cs["tick_fontsize"],
                frameon=True, edgecolor="lightgray", framealpha=0.9)

    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig(out_path, dpi=cs["dpi"], bbox_inches="tight")
    plt.close()


# ── Analysis 5: speaker / gender patterns ────────────────────────────────────

def analyze_speaker_gender_patterns(df: pd.DataFrame, out_dir: Path) -> None:
    """Gender × attack and speaker × attack summaries on peak spoof-CAM."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = df[df["attack"] != "unknown"].copy()
    if sub.empty:
        print("  [speaker_gender] No data — skipping.")
        return
    attacks = sorted(sub["attack"].unique())
    genders = sorted(sub["gender"].dropna().unique())
    
    
    for measure, measure_label in [("prob_spoof", "Spoof probability"),
                                    ("voiced_frac_sp", "Voiced fraction of spoof CAM"),
                                    ("sil_frac_sp", "Silence fraction of spoof CAM")]:
        if measure not in sub.columns or sub[measure].isna().all():
            continue
        gender_kw_rows: list[dict] = []
        for attack in attacks:
            sub_a = sub[sub["attack"] == attack]
            groups_ok = [sub_a[sub_a["gender"] == g][measure].dropna().values
                         for g in genders if len(sub_a[sub_a["gender"] == g]) >= 3]
            if len(groups_ok) >= 2:
                try:
                    _, p = kruskal(*groups_ok)
                    gender_kw_rows.append({"attack": attack, "measure": measure, "p_raw": p})
                except Exception:
                    pass

        if gender_kw_rows:
            _apply_bh_to_rows(gender_kw_rows)
            gkw = pd.DataFrame(gender_kw_rows)
            gkw.to_csv(out_dir / f"gender_kw_{measure}_by_attack.csv", index=False)
            sig = gkw[gkw["p_adj_bh"] < 0.05]
            print(f"  [speaker_gender] {measure_label}: {len(sig)} attacks show "
                  f"significant gender effect (BH p<0.05): {sig['attack'].tolist()}")

        # Plot: median measure per gender per attack
        summary_rows = []
        for g in genders:
            for a in attacks:
                vals = sub[(sub["gender"] == g) & (sub["attack"] == a)][measure].dropna()
                if len(vals) > 0:
                    summary_rows.append({"gender": g, "attack": a, "median": float(vals.median()), "n": len(vals)})
        if summary_rows:
            sdf = pd.DataFrame(summary_rows)
            pivot = sdf.pivot(index="attack", columns="gender", values="median")
            fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6), 4))
            pivot.plot(kind="bar", ax=ax, color=["#3498DB", "#E74C3C"][:len(genders)])
            ax.set_xlabel("Attack")
            ax.set_ylabel(f"Median {measure_label}")
            ax.set_title(f"{measure_label} by Gender and Attack")
            ax.legend(title="Gender")
            plt.xticks(rotation=45, ha="right")
            fig.tight_layout()
            fig.savefig(out_dir / f"gender_{measure}_by_attack.png", dpi=160)
            plt.close(fig)

    print(f"  [speaker_gender] Outputs saved to {out_dir}")


# ── Analysis 6: temporal position ────────────────────────────────────────────

def _temporal_analysis_one(
    sub: pd.DataFrame,
    col_norm: str,
    col_zone: str,
    cam_label: str,
    out_dir: Path,
) -> None:
    """Shared helper for spoof and bonafide temporal analyses."""
    attacks = sorted(sub["attack"].unique())
    groups  = [sub.loc[sub["attack"] == a, col_norm].values for a in attacks]
    groups_ok = [g for g in groups if len(g) >= 3]

    stat, p = (np.nan, np.nan)
    if len(groups_ok) >= 2:
        try:
            stat, p = kruskal(*groups_ok)
        except Exception:
            pass
    print(f"  [temporal {cam_label}] KW across attacks: stat={stat:.3f}, p={p:.4g}")

    # Summary CSV
    summary = sub.groupby("attack")[col_norm].agg(["median", "mean", "std", "count"]).reset_index()
    summary.columns = ["attack", "median_position", "mean_position", "std_position", "n"]
    n_total_filtered = int(sum(len(g) for g in groups_ok))
    summary["kw_stat"]       = stat
    summary["kw_p"]          = p
    summary["kw_epsilon_sq"] = _kw_epsilon_squared(float(stat), n_total_filtered, len(groups_ok))
    summary.to_csv(out_dir / f"temporal_{cam_label}_position_by_attack.csv", index=False)

    # Pairwise MW
    pw_df = _pairwise_mw(sub, "attack", col_norm)
    if not pw_df.empty:
        pw_df.to_csv(out_dir / f"temporal_{cam_label}_pairwise_mw.csv", index=False)
        pw_df[pw_df["p_adj_bh"] < 0.05].to_csv(
            out_dir / f"temporal_{cam_label}_pairwise_mw_significant.csv", index=False)

    # Zone fractions
    zone_df = sub.groupby(["attack", col_zone]).size().unstack(fill_value=0)
    zone_frac = zone_df.div(zone_df.sum(axis=1), axis=0)
    zone_frac.reset_index().to_csv(out_dir / f"temporal_{cam_label}_zone_fractions.csv", index=False)

    # Spearman correlation with logit margin (spoof only)
    if cam_label == "spoof" and "logit_margin" in sub.columns:
        margin_sub = sub[sub["logit_margin"].notna()]
        if len(margin_sub) > 10:
            rho, rho_p = spearmanr(margin_sub["logit_margin"], margin_sub[col_norm])
            print(f"  [temporal spoof] Spearman(logit_margin vs peak_pos): rho={rho:.3f}, p={rho_p:.4g}")

    n_attacks = len(attacks)

    # Violin / box plot
    fig, ax = plt.subplots(figsize=(max(8, n_attacks * 0.6), 5))
    if HAS_SEABORN:
        sns.violinplot(data=sub, x="attack", y=col_norm, order=attacks,
                       palette=sns.color_palette("tab20", n_attacks),
                       inner="box", cut=0, ax=ax)
    else:
        ax.boxplot([sub.loc[sub["attack"] == a, col_norm].values for a in attacks],
                   tick_labels=attacks, showfliers=False)
    ax.axhline(0.2, color="grey", lw=0.8, ls="--", label="early/mid")
    ax.axhline(0.8, color="grey", lw=0.8, ls=":",  label="mid/late")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Attack")
    ax.set_ylabel(f"Normalised peak {cam_label}-CAM position")
    ax.set_title(f"Temporal position of peak {cam_label}-CAM  (KW p={p:.3g})")
    plt.xticks(rotation=45, ha="right")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"temporal_{cam_label}_position_violin.png", dpi=160)
    plt.close(fig)

    # Stacked zone bar
    zone_plot = zone_frac.reindex(columns=["early", "mid", "late"], fill_value=0)
    fig2, ax2 = plt.subplots(figsize=(max(8, n_attacks * 0.6), 4))
    zone_plot.plot(kind="bar", stacked=True, ax=ax2, color=["#4CAF50", "#2196F3", "#FF5722"])
    ax2.set_xlabel("Attack")
    ax2.set_ylabel("Fraction of utterances")
    ax2.set_title(f"Peak {cam_label}-CAM temporal zone fraction by attack")
    ax2.legend(title="Zone")
    plt.xticks(rotation=45, ha="right")
    fig2.tight_layout()
    fig2.savefig(out_dir / f"temporal_{cam_label}_zone_stacked.png", dpi=160)
    plt.close(fig2)


def analyze_temporal_position(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    sub_sp = df[df["peak_sp_norm"].notna()].copy()
    if not sub_sp.empty:
        _temporal_analysis_one(sub_sp, "peak_sp_norm", "peak_sp_zone", "spoof", out_dir)

    sub_bf = df[df["peak_bf_norm"].notna()].copy()
    if not sub_bf.empty:
        _temporal_analysis_one(sub_bf, "peak_bf_norm", "peak_bf_zone", "bonafide", out_dir)

    print(f"  [temporal] Plots saved to {out_dir}")


# ── Analysis 7: silence ───────────────────────────────────────────────────────

def _silence_analysis_one(
    sub: pd.DataFrame,
    col: str,
    label: str,
    out_dir: Path,
) -> None:
    attacks = sorted(sub["attack"].unique())
    groups  = [sub.loc[sub["attack"] == a, col].values for a in attacks]
    groups_ok = [g for g in groups if len(g) >= 3]

    print(f"  [silence {label}] value distribution: "
      f"min={sub[col].min():.4f}, median={sub[col].median():.4f}, "
      f"max={sub[col].max():.4f}, frac_zero={( sub[col]==0).mean():.3f}")

    stat, p = np.nan, np.nan
    if len(groups_ok) >= 2:
        try:
            stat, p = kruskal(*groups_ok)
        except Exception:
            pass
    print(f"  [silence {label}] KW SIL frac across attacks: stat={stat:.3f}, p={p:.4g}")

    summary = sub.groupby("attack")[col].agg(["median", "mean", "std", "count"]).reset_index()
    summary.columns = ["attack", "median_sil_frac", "mean_sil_frac", "std_sil_frac", "n"]
    summary["kw_stat"] = stat
    summary["kw_p"] = p
    n_total_filtered = int(sum(len(g) for g in groups_ok))
    summary["kw_epsilon_sq"] = _kw_epsilon_squared(float(stat), n_total_filtered, len(groups_ok))
    summary.to_csv(out_dir / f"silence_{label}_fraction_by_attack.csv", index=False)

    pw_df = _pairwise_mw(sub, "attack", col)
    if not pw_df.empty:
        pw_df.to_csv(out_dir / f"silence_{label}_pairwise_mw.csv", index=False)
        pw_df[pw_df["p_adj_bh"] < 0.05].to_csv(
            out_dir / f"silence_{label}_pairwise_mw_significant.csv", index=False)

    fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6), 4))
    if HAS_SEABORN:
        sns.boxplot(data=sub, x="attack", y=col, order=attacks, ax=ax)
    else:
        ax.boxplot([sub.loc[sub["attack"] == a, col].values for a in attacks],
                   tick_labels=attacks, showfliers=False)
    ax.set_xlabel("Attack")
    ax.set_ylabel(f"Fraction of {label}-CAM mass on silence tokens")
    ax.set_title(f"Silence CAM fraction ({label})  (KW p={p:.3g})")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / f"silence_{label}_fraction_boxplot.png", dpi=160)
    plt.close(fig)


def analyze_silence(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for col, label in [("sil_frac_sp", "spoof"), ("sil_frac_bf", "bonafide")]:
        sub = df[df[col].notna() & (df["attack"] != "unknown")].copy()
        if sub.empty:
            print(f"  [silence {label}] No data — skipping.")
            continue
        _silence_analysis_one(sub, col, label, out_dir)
    print(f"  [silence] Outputs saved to {out_dir}")


# ── Analysis 8: phoneme context at peak ──────────────────────────────────────

def analyze_phoneme_context(
    df: pd.DataFrame,
    out_dir: Path,
    top_n: int = 15,
    min_bigram_count: int = 10,
    bootstrap_samples: int = 200,
) -> None:
    """Bigram (prev→peak, peak→next) frequencies per attack with enrichment tests."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _run_context(
        sub: pd.DataFrame,
        ph_col: str,
        prev_col: str,
        next_col: str,
        suffix: str,
    ) -> None:
        sub_ph = sub[sub[ph_col].notna()].copy()
        if sub_ph.empty:
            return
        attacks = sorted(sub_ph["attack"].unique())

        # Peak phoneme counts
        (sub_ph.groupby(["attack", ph_col]).size()
         .reset_index(name="count")
         .to_csv(out_dir / f"peak_{suffix}_phoneme_counts.csv", index=False))

        # Build bigrams
        sub_prev = sub_ph[sub_ph[prev_col].notna()].copy()
        sub_next = sub_ph[sub_ph[next_col].notna()].copy()

        prev_bg = (sub_prev.assign(bigram=sub_prev[prev_col] + "→" + sub_prev[ph_col])
                   .groupby(["attack", "bigram"]).size().reset_index(name="count"))
        next_bg = (sub_next.assign(bigram=sub_next[ph_col] + "→" + sub_next[next_col])
                   .groupby(["attack", "bigram"]).size().reset_index(name="count"))

        prev_bg.to_csv(out_dir / f"context_prev_{suffix}_bigrams.csv", index=False)
        next_bg.to_csv(out_dir / f"context_next_{suffix}_bigrams.csv", index=False)

        # Top bigram bar chart
        all_bg = pd.concat([
            prev_bg.assign(direction="prev→peak"),
            next_bg.assign(direction="peak→next"),
        ], ignore_index=True)
        top_bg_ids = (all_bg.groupby("bigram")["count"].sum()
                      .sort_values(ascending=False).head(top_n).index.tolist())
        bg_pivot = (all_bg[all_bg["bigram"].isin(top_bg_ids)]
                    .groupby(["bigram", "attack"])["count"].sum()
                    .unstack("attack").fillna(0).reindex(index=top_bg_ids))
        fig, ax = plt.subplots(figsize=(max(10, len(attacks) * 0.5), max(5, top_n * 0.4)))
        bg_pivot.plot(kind="barh", ax=ax, width=0.7)
        ax.set_xlabel("Count")
        ax.set_title(f"Top-{top_n} phoneme bigrams at peak {suffix}-CAM by attack")
        ax.legend(title="Attack", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"context_{suffix}_bigrams_bar.png", dpi=160)
        plt.close(fig)

        # Frequency-normalised enrichment (Fisher's exact, BH-corrected)
        enr_rows: list[dict] = []
        for direction, table in [("prev_to_peak", prev_bg), ("peak_to_next", next_bg)]:
            if table.empty:
                continue
            total_all = int(table["count"].sum())
            bg_total  = table.groupby("bigram")["count"].sum().to_dict()
            for atk in sorted(table["attack"].unique()):
                atk_sub   = table[table["attack"] == atk]
                n_atk     = int(atk_sub["count"].sum())
                n_not_atk = max(total_all - n_atk, 0)
                atk_counts = atk_sub.set_index("bigram")["count"].to_dict()
                for bigram, n_global in bg_total.items():
                    if n_global < min_bigram_count:
                        continue
                    n_atk_bg     = int(atk_counts.get(bigram, 0))
                    n_not_atk_bg = int(n_global - n_atk_bg)
                    p_att  = n_atk_bg / max(n_atk, 1)
                    p_glob = n_global / max(total_all, 1)
                    lift   = p_att / max(p_glob, 1e-12)
                    a = n_atk_bg
                    b = max(n_atk - n_atk_bg, 0)
                    c = n_not_atk_bg
                    d = max(n_not_atk - n_not_atk_bg, 0)
                    try:
                        odds_ratio, p_raw = fisher_exact([[a, b], [c, d]], alternative="two-sided")
                    except Exception:
                        odds_ratio, p_raw = np.nan, np.nan
                    enr_rows.append({
                        "direction": direction, "attack": atk, "bigram": bigram,
                        "count_attack": n_atk_bg, "count_global": n_global,
                        "p_attack": p_att, "p_global": p_glob,
                        "lift": lift, "log2_lift": _safe_log2(lift),
                        "odds_ratio": odds_ratio, "p_raw": p_raw,
                    })

        if enr_rows:
            _apply_bh_to_rows(enr_rows)
            for r in enr_rows:
                r["significant"] = bool(not np.isnan(r.get("p_adj_bh", np.nan)) and r["p_adj_bh"] < 0.05)
            enr_df = (pd.DataFrame(enr_rows)
                      .sort_values(["p_adj_bh", "count_attack"], ascending=[True, False]))
            enr_df.to_csv(out_dir / f"context_{suffix}_bigram_enrichment.csv", index=False)
            enr_df[enr_df["significant"]].to_csv(
                out_dir / f"context_{suffix}_bigram_enrichment_significant.csv", index=False)

            # Enrichment heatmap
            top_enr = (enr_df[enr_df["count_global"] >= min_bigram_count]
                       .assign(abs_log2=lambda x: x["log2_lift"].abs())
                       .sort_values("abs_log2", ascending=False).head(top_n))
            if not top_enr.empty:
                keep_bgs = top_enr["bigram"].unique().tolist()
                heat = (enr_df[enr_df["bigram"].isin(keep_bgs)]
                        .groupby(["bigram", "attack"])["log2_lift"].mean()
                        .unstack("attack").fillna(0.0).reindex(index=keep_bgs))
                fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6),
                                                max(5, len(keep_bgs) * 0.35)))
                _plot_heatmap(ax, heat, cmap="coolwarm", cbar_label="log2 lift")
                ax.set_title(f"Frequency-normalised bigram enrichment at peak {suffix}-CAM")
                fig.tight_layout()
                fig.savefig(out_dir / f"context_{suffix}_bigram_enrichment_heatmap.png", dpi=160)
                plt.close(fig)

            # Bootstrap CIs for top significant pairs
            if bootstrap_samples > 0:
                boot_rows: list[dict] = []
                for r in enr_rows:
                    if not r["significant"]:
                        continue
                    src = prev_bg if r["direction"] == "prev_to_peak" else next_bg
                    src_a = src[src["attack"] == r["attack"]]
                    total = int(src_a["count"].sum())
                    if total <= 1:
                        continue
                    bg_count = int(src_a.loc[src_a["bigram"] == r["bigram"], "count"].sum())
                    p_hat = bg_count / total
                    samples = np.random.binomial(total, p_hat, size=bootstrap_samples) / total
                    lo, hi = np.percentile(samples, [2.5, 97.5])
                    boot_rows.append({
                        "direction": r["direction"], "attack": r["attack"],
                        "bigram": r["bigram"], "p_hat": p_hat,
                        "ci95_low": float(lo), "ci95_high": float(hi), "n_total": total,
                    })
                if boot_rows:
                    pd.DataFrame(boot_rows).to_csv(
                        out_dir / f"context_{suffix}_bigram_bootstrap_ci.csv", index=False)

    sub_sp = df.copy()
    _run_context(sub_sp, "peak_phoneme", "prev_phoneme", "next_phoneme", "spoof")

    sub_bf = df.copy()
    _run_context(sub_bf, "peak_bf_phoneme", "prev_bf_phoneme", "next_bf_phoneme", "bonafide")

    print(f"  [context] Outputs saved to {out_dir}")


# ── Analysis 9: phonetic categories ─────────────────────────────────────────

def analyze_phonetic_categories(df: pd.DataFrame, out_dir: Path) -> None:
    """Aggregate CAM scores by broad phonetic category and test vs. attack."""
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for r in df.itertuples(index=False):
        for cam_type, scores in [("spoof", r.phoneme_scores_sp), ("bonafide", r.phoneme_scores_bf)]:
            if not isinstance(scores, dict) or not scores:
                continue
            per_cat: dict[str, list[float]] = defaultdict(list)
            for ph, sc in scores.items():
                per_cat[_phonetic_category(ph)].append(float(sc))
            cat_scores = {c: float(np.mean(v)) for c, v in per_cat.items()}
            total = sum(cat_scores.values())
            if total <= 0:
                continue
            for cat, val in cat_scores.items():
                rows.append({
                    "utt_id": r.utt_id, "attack": r.attack,
                    "category": cat, "cam_type": cam_type,
                    "score": val, "score_frac": val / total,
                })

    cat_long = pd.DataFrame(rows)
    if cat_long.empty:
        print("  [category] No data — skipping.")
        return
    cat_long = cat_long[cat_long["category"] != "unknown"].copy()
    categories = sorted(cat_long["category"].unique())  # recompute after filtering
    cat_long.to_csv(out_dir / "category_importance_long.csv", index=False)

    attacks    = sorted(cat_long["attack"].unique())
    categories = sorted(cat_long["category"].unique())

    for cam_type in ("spoof", "bonafide"):
        subset = cat_long[cat_long["cam_type"] == cam_type]
        label  = "sp" if cam_type == "spoof" else "bf"

        kw_rows: list[dict] = []
        for cat in categories:
            grp = subset[subset["category"] == cat]
            groups = [grp.loc[grp["attack"] == a, "score_frac"].dropna().values for a in attacks]
            groups = [g for g in groups if len(g) >= 3]
            if len(groups) < 2:
                continue
            n_total = int(sum(len(g) for g in groups))
            try:
                h, p = kruskal(*groups)
            except Exception:
                h, p = np.nan, np.nan
            kw_rows.append({
                "category": cat, "kw_stat": h, "p_raw": p,
                "n_attacks": len(groups), "n_total": n_total,
                "epsilon_sq": _kw_epsilon_squared(float(h), n_total, len(groups)),
            })

        if kw_rows:
            kw_df = pd.DataFrame(kw_rows)
            kw_df = _apply_bh_to_dataframe(kw_df)
            kw_df.sort_values("p_adj_bh").to_csv(out_dir / f"category_{label}_kw_test.csv", index=False)

            sig_cats = kw_df[kw_df["p_adj_bh"] < 0.05]["category"].tolist()
            pw_rows: list[dict] = []
            for cat in sig_cats:
                grp = subset[subset["category"] == cat]
                for a1, a2 in combinations(attacks, 2):
                    g1 = grp.loc[grp["attack"] == a1, "score_frac"].dropna().values
                    g2 = grp.loc[grp["attack"] == a2, "score_frac"].dropna().values
                    if len(g1) < 3 or len(g2) < 3:
                        continue
                    try:
                        u, p, rbc = _mw_rank_biserial(g1, g2)
                    except Exception:
                        u, p, rbc = np.nan, np.nan, np.nan
                    pw_rows.append({
                        "category": cat, "attack1": a1, "attack2": a2,
                        "u_stat": u, "rank_biserial": rbc,
                        "median_diff_attack1_minus_attack2": float(np.median(g1) - np.median(g2)),
                        "p_raw": p,
                    })
            if pw_rows:
                _apply_bh_to_rows(pw_rows)
                pw_df = pd.DataFrame(pw_rows).sort_values("p_adj_bh")
                pw_df.to_csv(out_dir / f"category_{label}_pairwise_mw.csv", index=False)
                pw_df[pw_df["p_adj_bh"] < 0.05].to_csv(
                    out_dir / f"category_{label}_pairwise_mw_significant.csv", index=False)

        # Heatmap
        heat = (subset.groupby(["category", "attack"])["score_frac"]
                .median().unstack("attack").fillna(0.0))
        if not heat.empty:
            fig, ax = plt.subplots(figsize=(max(8, len(attacks) * 0.6), max(4, len(heat) * 0.45)))
            _plot_heatmap(ax, heat, cmap="YlGnBu" if cam_type == "bonafide" else "YlOrRd",
                          cbar_label=f"Median normalised {cam_type} category CAM")
            ax.set_title(f"Phonetic category {cam_type}-CAM importance by attack")
            ax.set_xlabel("Attack")
            ax.set_ylabel("Category")
            fig.tight_layout()
            fig.savefig(out_dir / f"category_{label}_importance_heatmap.png", dpi=160)
            plt.close(fig)

    # Chi-square: category at peak phoneme × attack
    for ph_col, fname in [("peak_phoneme", "peak_category_chi2.csv"),
                           ("peak_bf_phoneme", "peak_bf_category_chi2.csv")]:
        peak_sub = df[df[ph_col].notna()].copy()
        peak_sub["peak_category"] = peak_sub[ph_col].map(_phonetic_category)  
        peak_sub = peak_sub[peak_sub["peak_category"] != "unknown"]
        if peak_sub.empty:
            continue
        peak_sub["peak_category"] = peak_sub[ph_col].map(_phonetic_category)
        ctab = pd.crosstab(peak_sub["attack"], peak_sub["peak_category"])
        ctab.to_csv(out_dir / fname.replace("chi2", "contingency"))
        if ctab.shape[0] >= 2 and ctab.shape[1] >= 2:
            try:
                chi2, p_chi2, dof, _ = chi2_contingency(ctab)
            except Exception:
                chi2, p_chi2, dof = np.nan, np.nan, np.nan
            pd.DataFrame([{"chi2": chi2, "p_raw": p_chi2, "dof": dof,
                            "n_total": int(ctab.values.sum())}]).to_csv(
                out_dir / fname, index=False)

    # Cohen's d discriminative power
    sp_sub = cat_long[cat_long["cam_type"] == "spoof"]
    bf_sub = cat_long[cat_long["cam_type"] == "bonafide"]
    disc: list[dict] = []
    for cat in categories:
        sp_sc = sp_sub[sp_sub["category"] == cat]["score_frac"].dropna().values
        bf_sc = bf_sub[bf_sub["category"] == cat]["score_frac"].dropna().values
        if len(sp_sc) >= 3 and len(bf_sc) >= 3:
            disc.append({
                "category": cat,
                "mean_spoof_frac": float(np.mean(sp_sc)),
                "mean_bonafide_frac": float(np.mean(bf_sc)),
                "cohens_d": _cohen_d(sp_sc, bf_sc),
                "n_spoof": len(sp_sc), "n_bonafide": len(bf_sc),
            })
    if disc:
        pd.DataFrame(disc).sort_values("cohens_d", key=abs, ascending=False).to_csv(
            out_dir / "category_discriminative_power.csv", index=False)

    print(f"[category] Outputs saved to {out_dir}")


# ── Diagnostics ───────────────────────────────────────────────────────────────

def diagnose_unknown_phonemes(df: pd.DataFrame, out_dir: Path) -> None:
    """Report phoneme labels that classify as 'unknown'."""
    out_dir.mkdir(parents=True, exist_ok=True)
    unknown_sources: dict[str, int] = {}

    # From phoneme score dicts
    for r in df.itertuples(index=False):
        for scores in [r.phoneme_scores_sp, r.phoneme_scores_bf]:
            for ph in (scores or {}).keys():
                _phonetic_category(ph, debug_unknown=unknown_sources)

    # From peak/context columns
    for col in ["peak_phoneme", "prev_phoneme", "next_phoneme",
                "peak_bf_phoneme", "prev_bf_phoneme", "next_bf_phoneme"]:
        for ph in df[col].dropna().unique():
            _phonetic_category(ph, debug_unknown=unknown_sources)

    if not unknown_sources:
        print("  [diagnostics] No unknown phonemes found.")
        return

    rows = [
        {"source": ("None/null" if k == "none" else f"Unrecognized IPA: {k.replace('unrecognized:', '')}"),
         "count": v}
        for k, v in sorted(unknown_sources.items(), key=lambda kv: -kv[1])
    ]
    udf = pd.DataFrame(rows)
    udf.to_csv(out_dir / "unknown_phoneme_sources.csv", index=False)
    print(f"[diagnostics] {udf['count'].sum()} unknown phoneme occurrences. "
          f"See {out_dir / 'unknown_phoneme_sources.csv'}")


# ── Analysis 10: speaker traits ───────────────────────────────────────────────

def analyze_speaker_traits(
    df: pd.DataFrame,
    out_dir: Path,
    top_n: int = 15,
    min_utts: int = 5,
) -> None:
    """Speaker-specific phoneme usage and delta-vs-attack-mean analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sub = df[df["speaker_id"].astype(str).str.lower() != "unknown"].copy()
    if sub.empty:
        print("  [speaker] No known speaker_id values — skipping.")
        return

    overview = (sub.groupby("speaker_id", as_index=False)
                .agg(n_utts=("utt_id", "count"),
                     n_attacks=("attack", "nunique"),
                     mean_prob_spoof=("prob_spoof", "mean"),
                     mean_peak_sp_norm=("peak_sp_norm", "mean"),
                     mean_sil_frac_sp=("sil_frac_sp", "mean"))
                .sort_values("n_utts", ascending=False))
    overview.to_csv(out_dir / "speaker_overview.csv", index=False)

    eligible_ids = set(overview.loc[overview["n_utts"] >= min_utts, "speaker_id"].astype(str))
    eligible = sub[sub["speaker_id"].isin(eligible_ids)].copy()
    if eligible.empty:
        print(f"  [speaker] No speakers with >= {min_utts} utterances — overview saved.")
        return

    # Attack baseline for delta computation
    atk_baseline = (eligible.groupby("attack", as_index=False)
                    .agg(attack_mean_prob_spoof=("prob_spoof", "mean"),
                         attack_mean_peak_sp_norm=("peak_sp_norm", "mean"),
                         attack_mean_sil_frac_sp=("sil_frac_sp", "mean")))

    spk_atk = (eligible.groupby(["speaker_id", "attack"], as_index=False)
               .agg(n_utts=("utt_id", "count"),
                    mean_prob_spoof=("prob_spoof", "mean"),
                    mean_peak_sp_norm=("peak_sp_norm", "mean"),
                    mean_sil_frac_sp=("sil_frac_sp", "mean"))
               .merge(atk_baseline, on="attack", how="left"))
    for col in ["prob_spoof", "peak_sp_norm", "sil_frac_sp"]:
        spk_atk[f"delta_{col}"] = spk_atk[f"mean_{col}"] - spk_atk[f"attack_mean_{col}"]
    spk_atk.to_csv(out_dir / "speaker_attack_delta_vs_attack_mean.csv", index=False)

    # Heatmap: Δ prob_spoof per speaker × attack
    heat_prob = (spk_atk.pivot_table(index="speaker_id", columns="attack",
                                     values="delta_prob_spoof", aggfunc="mean").fillna(0.0))
    if not heat_prob.empty:
        fig, ax = plt.subplots(figsize=(max(8, heat_prob.shape[1] * 0.7),
                                        max(5, heat_prob.shape[0] * 0.35)))
        _plot_heatmap(ax, heat_prob, cmap="coolwarm", cbar_label="Δ prob_spoof vs attack mean")
        ax.set_title("Speaker-dependent spoof propensity by attack")
        fig.tight_layout()
        fig.savefig(out_dir / "speaker_attack_delta_prob_heatmap.png", dpi=160)
        plt.close(fig)

    # Phoneme-level speaker traits
    phon_rows: list[dict] = []
    for r in eligible.itertuples(index=False):
        scores = r.phoneme_scores_sp
        if not isinstance(scores, dict) or not scores:
            continue
        total = float(sum(v for v in scores.values() if v > 0))
        if total <= 0:
            continue
        for ph, sc in scores.items():
            if sc > 0:
                phon_rows.append({"speaker_id": str(r.speaker_id), "attack": str(r.attack),
                                   "phoneme": ph, "score_frac": sc / total})

    phon_long = pd.DataFrame(phon_rows)
    if phon_long.empty:
        print("  [speaker] No phoneme score dicts available.")
        return

    global_ph = (phon_long.groupby("phoneme", as_index=False)["score_frac"]
                 .mean().rename(columns={"score_frac": "global_mean"}))
    spk_ph = (phon_long.groupby(["speaker_id", "phoneme"], as_index=False)
              .agg(mean_score_frac=("score_frac", "mean"), n_obs=("score_frac", "count"))
              .merge(global_ph, on="phoneme", how="left"))
    spk_ph["delta"] = spk_ph["mean_score_frac"] - spk_ph["global_mean"]
    spk_ph.to_csv(out_dir / "speaker_phoneme_delta_global.csv", index=False)

    keep_ph = (spk_ph.groupby("phoneme")["delta"]
               .agg(lambda x: float(np.mean(np.abs(x))))
               .sort_values(ascending=False).head(top_n * 2).index.tolist())
    heat_spk = (spk_ph[spk_ph["phoneme"].isin(keep_ph)]
                .pivot_table(index="speaker_id", columns="phoneme", values="delta", aggfunc="mean")
                .fillna(0.0))
    if not heat_spk.empty:
        fig, ax = plt.subplots(figsize=(max(9, heat_spk.shape[1] * 0.5),
                                        max(5, heat_spk.shape[0] * 0.35)))
        _plot_heatmap(ax, heat_spk, cmap="coolwarm", cbar_label="Δ phoneme score vs global mean")
        ax.set_title("Speaker-specific phoneme traits (vs global mean)")
        fig.tight_layout()
        fig.savefig(out_dir / "speaker_phoneme_delta_heatmap.png", dpi=160)
        plt.close(fig)

    print(f"  [speaker] Outputs saved to {out_dir}")


# ── Summary and significance consolidation ────────────────────────────────────

def save_summary_stats(df: pd.DataFrame, out_dir: Path, dataset_label: str = "dataset") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset":      dataset_label,
        "n_utterances": len(df),
        "n_attacks":    df["attack"].nunique(),
        "n_speakers":   df["speaker_id"].nunique(),
        "attacks":      ",".join(sorted(df["attack"].dropna().unique().astype(str))),
        "n_spoof":      int((df["label"] == "spoof").sum()),
        "n_bonafide":   int((df["label"] == "bonafide").sum()),
        "median_peak_sp": float(df["peak_sp"].median()),
        "median_peak_bf": float(df["peak_bf"].median()),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "corpus_summary.csv", index=False)

    # Accuracy chart
    has_pred = df[df["pred_label"] != "unknown"]
    if not has_pred.empty:
        acc = (has_pred.groupby("attack")
               .apply(lambda x: (x["pred_label"] == x["label"]).mean(), include_groups=False)
               .reset_index(name="accuracy"))
        acc.to_csv(out_dir / "per_attack_accuracy.csv", index=False)

        fig, ax = plt.subplots(figsize=(max(8, len(acc) * 0.6), 4))
        ax.bar(acc["attack"], acc["accuracy"], color="#4472C4")
        ax.axhline(0.5, color="red", lw=0.8, ls="--", label="chance")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Attack")
        ax.set_ylabel("CM3 accuracy")
        ax.set_title(f"Per-attack CM3 prediction accuracy ({dataset_label})")
        plt.xticks(rotation=45, ha="right")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "per_attack_accuracy.png", dpi=160)
        plt.close(fig)

    print(f"  [summary] Stats saved to {out_dir}")


def save_significance_summary(root_out_dir: Path) -> None:
    """Collect all BH-significant findings into one consolidated CSV."""
    rows: list[dict] = []
    keep_cols = ["phoneme", "category", "attack", "group1", "group2",
                 "attack1", "attack2", "bigram", "direction",
                 "kw_stat", "chi2", "u_stat", "rank_biserial", "epsilon_sq",
                 "p_raw", "p_adj_bh", "median_diff_g1_minus_g2",
                 "median_diff_attack1_minus_attack2", "log2_lift", "odds_ratio"]

    def _collect(csv_path: Path, analysis: str, test_name: str,
                 filter_col: str = "p_adj_bh", threshold: float = 0.05) -> None:
        if not csv_path.exists():
            return
        try:
            frame = pd.read_csv(csv_path)
        except Exception:
            return
        if filter_col in frame.columns:
            frame = frame[frame[filter_col] < threshold]
        if frame.empty:
            return
        for _, r in frame.iterrows():
            payload = {c: r.get(c, np.nan) for c in keep_cols if c in frame.columns}
            payload["analysis"] = analysis
            payload["test"]     = test_name
            rows.append(payload)

    mappings = [
        ("phoneme_importance/phoneme_kw_test.csv",                     "phoneme_importance",    "kruskal_wallis"),
        ("phoneme_importance/phoneme_pairwise_mw.csv",                 "phoneme_importance",    "mannwhitney_pairwise"),
        ("phoneme_importance/phoneme_bf_kw_test.csv",                  "phoneme_importance_bf", "kruskal_wallis"),
        ("phoneme_importance/phoneme_bf_pairwise_mw.csv",              "phoneme_importance_bf", "mannwhitney_pairwise"),
        ("temporal_position/temporal_spoof_pairwise_mw.csv",           "temporal_position",     "mannwhitney_pairwise"),
        ("temporal_position/temporal_bonafide_pairwise_mw.csv",        "temporal_position_bf",  "mannwhitney_pairwise"),
        ("silence/silence_spoof_pairwise_mw.csv",                      "silence",               "mannwhitney_pairwise"),
        ("silence/silence_bonafide_pairwise_mw.csv",                   "silence_bf",            "mannwhitney_pairwise"),
        ("phoneme_context/context_spoof_bigram_enrichment.csv",        "phoneme_context",       "fisher_enrichment"),
        ("phoneme_context/context_bonafide_bigram_enrichment.csv",     "phoneme_context_bf",    "fisher_enrichment"),
        ("phonetic_category/category_sp_kw_test.csv",                  "phonetic_category",     "kruskal_wallis"),
        ("phonetic_category/category_sp_pairwise_mw.csv",              "phonetic_category",     "mannwhitney_pairwise"),
        ("phonetic_category/category_bf_kw_test.csv",                  "phonetic_category_bf",  "kruskal_wallis"),
        ("phonetic_category/category_bf_pairwise_mw.csv",              "phonetic_category_bf",  "mannwhitney_pairwise"),
        ("phonetic_category/peak_category_chi2.csv",                   "phonetic_category",     "chi2_peak_category"),
        ("phonetic_category/peak_bf_category_chi2.csv",                "phonetic_category_bf",  "chi2_peak_category"),
    ]
    for rel, analysis, test in mappings:
        _collect(root_out_dir / rel, analysis, test)

    out_path = root_out_dir / "summary" / "statistical_significance_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  [summary] Significant results → {out_path}")


def print_significance_summary(out_dir: Path) -> None:
    """Print a human-readable summary of all significant findings to stdout."""
    print("\n" + "="*60)
    print("STATISTICAL SIGNIFICANCE SUMMARY (BH-adjusted p < 0.05)")
    print("="*60)

    checks = [
        ("Phoneme importance (spoof CAM) — KW",
         out_dir / "phoneme_importance/phoneme_kw_test.csv", "phoneme", "p_adj_bh"),
        ("Phoneme importance (bonafide CAM) — KW",
         out_dir / "phoneme_importance/phoneme_bf_kw_test.csv", "phoneme", "p_adj_bh"),
        ("Temporal position (spoof) — pairwise MW",
         out_dir / "temporal_position/temporal_spoof_pairwise_mw.csv", ["group1","group2"], "p_adj_bh"),
        ("Temporal position (bonafide) — pairwise MW",
         out_dir / "temporal_position/temporal_bonafide_pairwise_mw.csv", ["group1","group2"], "p_adj_bh"),
        ("Silence fraction (spoof) — pairwise MW",
         out_dir / "silence/silence_spoof_pairwise_mw.csv", ["group1","group2"], "p_adj_bh"),
        ("Silence fraction (bonafide) — pairwise MW",
         out_dir / "silence/silence_bonafide_pairwise_mw.csv", ["group1","group2"], "p_adj_bh"),
        ("Phonetic category (spoof) — KW",
         out_dir / "phonetic_category/category_sp_kw_test.csv", "category", "p_adj_bh"),
        ("Phonetic category (bonafide) — KW",
         out_dir / "phonetic_category/category_bf_kw_test.csv", "category", "p_adj_bh"),
        ("Boundary dist by attack — pairwise MW",
         out_dir / "boundary_effects/boundary_dist_pairwise_mw.csv", ["group1","group2"], "p_adj_bh"),
        ("Gender effect on CAM — KW by attack",
         out_dir / "speaker_gender_patterns/gender_kw_by_attack.csv", "attack", "p_adj_bh"),
        ("Voicing effects — by attack",
         out_dir / "voicing_effects/voicing_tests_by_attack.csv", "attack", "p_adj_bh"),
    ]

    any_found = False
    for label, path, id_col, pcol in checks:
        if not Path(path).exists():
            continue
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if pcol not in frame.columns:
            continue
        sig = frame[frame[pcol] < 0.05]
        if sig.empty:
            print(f"\n{label}: no significant results")
            continue
        any_found = True
        if isinstance(id_col, list):
            ids = [f"{r[id_col[0]]} vs {r[id_col[1]]}" for _, r in sig.iterrows()]
        else:
            ids = sig[id_col].tolist()
        print(f"\n{label}: {len(sig)} significant")
        for item, pval in zip(ids, sig[pcol].values):
            print(f"    {item}  (p_adj={pval:.4g})")

    if not any_found:
        print("  No significant results found across any analysis.")
    print("="*60 + "\n")


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Corpus-level GradCAM analysis")
    p.add_argument("--explain-root",     default="./outputs/explain")
    p.add_argument("--protocol",
                   default=str(Path(os.environ.get("ASVSPOOF5_ROOT", "./data/ASVspoof5"))
                               / "ASVspoof5_protocols" / "ASVspoof5.eval.track_1.tsv"))
    p.add_argument("--sets",             default="E",
                   help="Comma-separated set prefixes: D=dev, E=eval")
    p.add_argument("--out-dir",          default="./outputs/stats")
    p.add_argument("--resume-from",      default=None,
                   help="Path to a previously saved utterance_data_full.pkl to skip loading.")
    p.add_argument("--top-n-phonemes",   type=int, default=25)
    p.add_argument("--min-phoneme-utts", type=int, default=1000,
                   help="Ignore phonemes seen in fewer utterances when picking the top N.")
    p.add_argument("--speakers",         default="E_3699,E_1389,E_4315",
                   help="Comma-separated speakers for the per-speaker ranking (Fig. 3).")
    p.add_argument("--top-n-context",    type=int, default=15)
    p.add_argument("--min-bigram-count", type=int, default=10)
    p.add_argument("--bootstrap-samples", type=int, default=200)
    p.add_argument("--top-n-speaker-traits", type=int, default=15)
    p.add_argument("--speaker-min-utts", type=int, default=5)
    p.add_argument("--n-workers",        type=int, default=8,
                   help="Parallel workers for loading utterance files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sets = [s.strip().upper() for s in args.sets.split(",")]
    dataset_label = ({"D": "dev", "E": "eval"}.get(",".join(sorted(sets)))
                     or "+".join(sorted(sets)))

    explain_root = Path(args.explain_root)
    out_dir      = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # ── Load or resume ────────────────────────────────────────────────────────
    if args.resume_from:
        pkl_path = Path(args.resume_from)
        print(f"Resuming from pickle: {pkl_path}")
        df = pd.read_pickle(pkl_path)
        print(f"  Loaded {len(df)} utterances from pickle")
    else:
        print(f"Loading protocol: {args.protocol}")
        protocol = load_protocol(Path(args.protocol))
        print(f"  {len(protocol)} protocol entries")

        print(f"\nScanning: {explain_root}  (sets={sets}, workers={args.n_workers})")
        df = load_all_utterances(explain_root, protocol, sets, n_workers=args.n_workers)
        print(f"  Loaded {len(df)} utterances with valid CAM data")

        if df.empty:
            print("No data found — check --explain-root and --sets.")
            return
        
        # Save full pickle (includes dict columns) for fast resume
        pkl_out = out_dir / "utterance_data_full.pkl"
        df.to_pickle(pkl_out)
        print(f"  Saved full DataFrame to {pkl_out}  (use --resume-from {pkl_out} to skip loading next time)")

    if df.empty:
        print("No data — exiting.")
        return

    n_before = len(df)
    df = df[df["attack"] != "unknown"].copy()
    if len(df) < n_before:
        print(f"  Dropped {n_before - len(df)} utterances with unknown attack; {len(df)} remain")
    if df.empty:
        print("No utterances with known attack types — cannot proceed.")
        return

    # Save flat utterance table (no dict columns)
    df.drop(columns=["phoneme_scores_sp", "phoneme_scores_bf"],
            errors="ignore").to_csv(out_dir / "utterance_data.csv", index=False)

    print("\n=== Diagnostics ===")
    diagnose_unknown_phonemes(df, out_dir / "diagnostics")

    print("\n=== Analysis 1: Phoneme importance ===")
    analyze_phoneme_importance(df, out_dir / "phoneme_importance",
                                top_n=args.top_n_phonemes, min_utts=args.min_phoneme_utts,
                                dataset_label=dataset_label)

    print("\n=== Analysis 2: Boundary effects ===")
    analyze_boundary_effects(df, out_dir / "boundary_effects")

    print("\n=== Analysis 3: Voicing effects ===")
    analyze_voicing_effects(df, out_dir / "voicing_effects")

    print("\n=== Analysis 4: Discriminative phonemes ===")
    analyze_discriminative_phonemes(df, out_dir / "discriminative_phonemes",
                                    speakers=[s.strip() for s in args.speakers.split(",") if s.strip()])

    print("\n=== Analysis 5: Speaker / gender patterns ===")
    analyze_speaker_gender_patterns(df, out_dir / "speaker_gender_patterns")

    print("\n=== Analysis 6: Temporal position ===")
    analyze_temporal_position(df, out_dir / "temporal_position")

    print("\n=== Analysis 7: Silence analysis ===")
    analyze_silence(df, out_dir / "silence")

    print("\n=== Analysis 8: Phoneme context ===")
    analyze_phoneme_context(df, out_dir / "phoneme_context",
                             top_n=args.top_n_context,
                             min_bigram_count=args.min_bigram_count,
                             bootstrap_samples=args.bootstrap_samples)

    print("\n=== Analysis 9: Phonetic categories ===")
    analyze_phonetic_categories(df, out_dir / "phonetic_category")

    print("\n=== Summary stats ===")
    save_summary_stats(df, out_dir / "summary", dataset_label=dataset_label)

    print("\n=== Analysis 10: Speaker traits ===")
    analyze_speaker_traits(df, out_dir / "speaker_traits",
                            top_n=args.top_n_speaker_traits,
                            min_utts=args.speaker_min_utts)

    print_significance_summary(out_dir)

    save_significance_summary(out_dir)
    print(f"\nAll outputs saved under: {out_dir}")


if __name__ == "__main__":
    main()
