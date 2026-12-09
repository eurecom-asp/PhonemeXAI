<div align="center">

# PhonemeXAI

### Why Do You Say It Like That?
**A Phoneme-level Framework for Explainable Speech Deepfake Detection**

[![arXiv](https://img.shields.io/badge/arXiv-2607.08586-b31b1b.svg)](https://arxiv.org/abs/2607.08586v2)
[![IEEE SLT 2026](https://img.shields.io/badge/IEEE%20SLT-2026-008985.svg)](https://arxiv.org/abs/2607.08586)
[![Python 3.10](https://img.shields.io/badge/python-3.10-3776ab.svg)](environment.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Anna Taylor¹, Michele Panariello¹, Massimiliano Todisco¹, Chiara Galdi¹, Nicholas Evans¹, Driss Matrouf²<br>
<sub>¹EURECOM, Sophia Antipolis, France &nbsp;·&nbsp; ²Laboratoire Informatique d'Avignon, Avignon Université, France</sub>

<img src="docs/figures/pipeline.png" alt="PhonemeXAI pipeline: input audio, WavLM Base+ feature extractor, temporal CNN classifier, bona fide and spoof Grad-CAM maps, phoneme-level explanations" width="100%">

</div>

Self-supervised detectors can classify speech deepfakes accurately, but they don't say **why**. PhonemeXAI is a post-hoc framework that connects the detector's evidence with **phonetic cues** that people can interpret. It computes Grad-CAM maps for both classes of a WavLM-based detector, aligns them to phones and pauses using Whisper and the Bournemouth Forced Aligner, and tests which phonetic cues carry the most evidence across attacks and speakers on ASVspoof 5.

## Results at a glance

| **8.52%** | **97%** | **124 / 136** | **33** | **15 / 16** |
|:---:|:---:|:---:|:---:|:---:|
| pooled EER on the ASVspoof 5 evaluation set | of phonemes carry attack-dependent spoof evidence | attack pairs differ in where the evidence sits in time | different phonemes are some speaker's #1 most discriminative cue | attacks with a gender-dependent spoof probability |

<p align="center">
  <img src="docs/figures/gradcam_example.png" alt="Phoneme-aligned bona fide (top) and spoof (bottom) Grad-CAM curves over a mel spectrogram" width="90%"><br>
  <sub>Phoneme-aligned <b>bona fide</b> (top) and <b>spoof</b> (bottom) Grad-CAM over a mel spectrogram. The two maps can overlap.</sub>
</p>

## Key findings

### Q1. Which phonemes and phonetic classes matter?

Phoneme importance depends strongly on the attack. All of the top 25 phonemes differ across attacks (Kruskal-Wallis, p<sub>BH</sub> < 0.001). For /oʊ/, attack identity alone explains **13.5%** of the variance in importance.

| Rank | spoof-CAM phoneme | ε² | bona fide-CAM phoneme | ε² |
|:---:|:---:|:---:|:---:|:---:|
| 1 | /oʊ/ | **0.135** | /ʌ/ | **0.113** |
| 2 | /ɛ/ | 0.115 | /ɛ/ | 0.110 |
| 3 | /aɪ/ | 0.113 | /ɹ/ | 0.108 |

<p align="center">
  <img src="docs/figures/category_sp_importance_heatmap.png" alt="Heatmap of median normalized spoof-CAM mass per phonetic category for each ASVspoof 5 attack and bona fide speech" width="90%">
</p>

**Vowels and stops** carry the most spoof evidence across attacks. The hardest attacks, A24 and A28 (EER > 20%), look most like bona fide speech, with more weight on vowels and less on stops.

### Q2. Where in the signal is the evidence?

<p align="center">
  <img src="docs/figures/boundary_relative_position_hist.png" alt="Histogram of the relative position of Grad-CAM peaks within phones, for spoof and bona fide predictions" width="65%">
</p>

**Bona fide** evidence sits at the **transitions between phones** (median ≈ 10–15 ms from a boundary). **Spoof** evidence clusters **inside phones** (≈ 37–56 ms). The distance to the boundary differs for **124 of 136** attack pairs.

### Q3. Does the evidence depend on the speaker?

<p align="center">
  <img src="docs/figures/phoneme_ranking_by_speaker.png" alt="Most discriminative phonemes (median spoof-CAM minus bona fide-CAM) for three speakers" width="85%">
</p>

- **No single phoneme dominates.** Two random speakers share only 2.1 of their top 5 phonemes on average.
- **Speaker gender matters.** It significantly affects the spoof probability for every attack except MaryTTS. It also affects how Grad-CAM mass is spread over non-speech and pause segments, for 12 of 16 attacks and for bona fide speech.

The detector does not rely on a fixed set of phonemes that are informative for everyone. It adapts to speaker-specific acoustic and demographic characteristics, and the analysis shows **substantial variation in how vulnerable each speaker is**.

## Pipeline

The same audio goes through two branches. The **detector** classifies it and Grad-CAM shows where its evidence is. The **aligner** finds where each phone and pause is. The two branches meet when the CAM is averaged over each aligned segment.

```mermaid
flowchart LR
    A(["audio"])

    subgraph DET["Detector"]
        direction LR
        W["WavLM Base+<br/>(frozen)"] --> C["1-D CNN<br/>(512 ch)"] --> P["masked<br/>avg-pool"] --> L(["bona fide / spoof<br/>logits"])
    end

    subgraph ALN["Phone alignment"]
        direction LR
        T["Whisper Turbo<br/>transcript"] --> F["BFA / CUPE-2i<br/>phone + pause segments"]
    end

    A --> W
    A --> T
    C -- "Grad-CAM<br/>(last conv)" --> G["bona fide-CAM<br/>spoof-CAM"]
    G --> S["mean CAM<br/>per segment"]
    F --> S
    S --> K["Kruskal-Wallis · BH · ε²<br/>χ² · speaker analyses"]

    classDef feat fill:#e3f3ea,stroke:#48aa78,color:#242634
    classDef cls fill:#e6edf8,stroke:#6991d2,color:#242634
    classDef xai fill:#f2e3f2,stroke:#800080,color:#242634
    classDef stats fill:#f8e1eb,stroke:#c42667,color:#242634
    class W feat
    class C,P,L cls
    class T,F,G,S xai
    class K stats
```

| Stage | Script | Paper section |
|---|---|---|
| 1. Train detector | `detector/train.py` | III-A, IV-B |
| 2. Evaluate detector (pooled + per-attack EER) | `detector/evaluate.py` | V-A |
| 3. Grad-CAM → phoneme attribution, per utterance | `xai/explain.py` | III-B, III-C |
| 4. Corpus statistics | `analysis/corpus_stats.py` | III-D, V-B to V-E, Table I, Figs. 2–3 |

## Setup

```bash
git clone https://github.com/eurecom-asp/PhonemeXAI.git && cd PhonemeXAI
conda env create -f environment.yml
conda activate phonemexai
```

`espeak-ng` must be installed separately and on `PATH` for the forced aligner. If you built it from source, set `ESPEAK_BUILD=/path/to/espeak-ng-build`.

### Data

Download [ASVspoof 5](https://www.asvspoof.org/) and point `ASVSPOOF5_ROOT` at a directory laid out as:

```
$ASVSPOOF5_ROOT/
├── flac_T/  flac_D/  flac_E/
└── ASVspoof5_protocols/
    ├── ASVspoof5.train.tsv
    ├── ASVspoof5.dev.track_1.tsv
    └── ASVspoof5.eval.track_1.tsv
```

### Environment variables

| Variable | Default | Used by |
|---|---|---|
| `ASVSPOOF5_ROOT` | `./data/ASVspoof5` | all |
| `CKPT_DIR` | `./checkpoints` | train, evaluate |
| `CM_CKPT` | `./checkpoints/CM_best.pt` | evaluate, explain |
| `WAVLM_NAME` | `microsoft/wavlm-base-plus` | train, evaluate, explain |
| `BFA_CKPT` | unset (aligner downloads `en_libri1000_ua01c_e4_val_GER=0.2186.ckpt`) | explain |
| `PHONEMEXAI_CACHE` | `~/.cache` | explain (HF / Whisper / torch caches) |
| `ESPEAK_BUILD` | unset | explain |

## Usage

**Checkpoints.** See [`checkpoints/README.md`](checkpoints/README.md) for the expected layout.

**1. Train.** Hyper-parameters are module-level constants at the top of `detector/train.py`. The paper config is the default: 512 channels, kernel 5, cosine LR with warmup, 200 epochs, seed 1234. Checkpoints are written to `checkpoints/`.

```bash
python detector/train.py                              # one GPU
torchrun --nproc-per-node=2 detector/train.py         # two GPUs, as for the paper model
```

**2. Evaluate.**

```bash
python detector/evaluate.py
```

**3. Explain.** This runs on one GPU and can be sharded across jobs.

```bash
# single utterance with figures
python xai/explain.py --run-set single --audio-path $ASVSPOOF5_ROOT/flac_E/E_0009977947.flac \
    --out-dir outputs/single/E_0009977947

# full eval set, 2 shards
python xai/explain.py --run-set eval --num-shards 2 --shard-index 0 --skip-figures
python xai/explain.py --run-set eval --num-shards 2 --shard-index 1 --skip-figures
```

Each utterance gets a folder under `outputs/explain/` containing:

- the Whisper transcript (`whisper_output.srt.json`)
- BFA phone timestamps (`phonemes.json`)
- frame-level CAMs (`cam_bonafide.npy`, `cam_spoof.npy`, `cam_times_sec.npy`)
- one bona fide-CAM and one spoof-CAM score per aligned segment (`segment_scores.json`: mean CAM over the frames of the segment)
- per-phoneme scores (`phoneme_rankings.json`: segment scores averaged over the occurrences of each phoneme) and Grad-CAM diagnostics
- optional figures

**4. Statistics.** This stage is CPU only.

```bash
python analysis/corpus_stats.py --explain-root outputs/explain --sets E --out-dir outputs/stats --n-workers 8
```

The scores are computed from the saved CAMs and alignments: the mean CAM of each segment, averaged over the occurrences of each phoneme. Pass `--resume-from outputs/stats/utterance_data_full.pkl` to re-run the tests without re-reading every utterance.

### Outputs by paper section

| Paper | Output |
|---|---|
| Table I (attack-dependent phonemes) | `outputs/stats/phoneme_importance/phoneme_kw_test.csv` (spoof-CAM), `phoneme_bf_kw_test.csv` (bona fide-CAM) |
| Fig. 2 (CAM peak position within phones) | `outputs/stats/boundary_effects/boundary_relative_position_hist.png` |
| Non-speech attribution (V-D) | `outputs/stats/silence/` |
| Phonetic categories (KW and χ² tests) | `outputs/stats/phonetic_category/` |
| Fig. 3 (per-speaker phoneme ranking) | `outputs/stats/discriminative_phonemes/phoneme_ranking_by_speaker.png` |
| Gender effects (V-E) | `outputs/stats/speaker_gender_patterns/` |

## Citation

```bibtex
@inproceedings{taylor2026phonemexai,
  title     = {Why Do You Say It Like That? A Phoneme-level Framework for Explainable Speech Deepfake Detection},
  author    = {Taylor, Anna and Panariello, Michele and Todisco, Massimiliano and Galdi, Chiara and Evans, Nicholas and Matrouf, Driss},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026},
  note      = {arXiv:2607.08586v2}
}
```

## Acknowledgments

This work was supported by state funding managed by the Agence Nationale de la Recherche under the France 2030 program, with the reference: https://doi.org/10.67599/ANR-22-PECY-0011.
Ce travail a bénéficié d'une aide de l’État gérée par l'Agence Nationale de la Recherche au titre de France 2030 portant la référence « https://doi.org/10.67599/ANR-22-PECY-0011 »

## License

MIT. See [LICENSE](LICENSE).
