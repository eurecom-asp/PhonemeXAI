# PhonemeXAI

Code for **"Why Do You Say It Like That? A Phoneme-level Framework for Explainable Speech Deepfake Detection"**, accepted at IEEE SLT 2026. [arXiv:2607.08586](https://arxiv.org/abs/2607.08586)

PhonemeXAI is a post-hoc framework that explains *why* a speech deepfake detector labels an utterance bona fide or spoof. It computes Grad-CAM maps for both classes of a WavLM-based detector, aligns them to phones and pauses using Whisper and the Bournemouth Forced Aligner, and tests across attacks and speakers on ASVspoof 5 which phonetic cues carry the evidence.

## Pipeline

```
audio ──► WavLM Base+ (frozen) ──► 1-D CNN (512 ch) ──► masked avg-pool ──► [bona fide, spoof] logits
                                        │
                                        └─ Grad-CAM (last conv) ──► bona fide-CAM, spoof-CAM
audio ──► Whisper Turbo ──► transcript ──► BFA / CUPE-2i ──► phone + pause segments
                                                     │
                       mean CAM per segment ◄────────┘ ──► Kruskal-Wallis / BH / ε², χ², speaker analyses
```

| Stage | Script | Paper section |
|---|---|---|
| 1. Train detector | `detector/train.py` | III-A, IV-B |
| 2. Evaluate detector (pooled + per-attack EER) | `detector/evaluate.py` | V-A |
| 3. Grad-CAM → phoneme attribution, per utterance | `xai/explain.py` | III-B, III-C |
| 4. Corpus statistics | `analysis/corpus_stats.py` | III-D, V-B to V-E, Table I, Figs. 2–3 |

In the code, the detector is called **CM3**, so the checkpoints are named `CM3_*.pt`.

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
| `CM_CKPT` | `./checkpoints/scheduler_cap512/CM3_best.pt` | evaluate, explain |
| `WAVLM_NAME` | `microsoft/wavlm-base-plus` | train, evaluate, explain |
| `BFA_CKPT` | unset (aligner downloads `en_libri1000_ua01c_e4_val_GER=0.2186.ckpt`) | explain |
| `PHONEMEXAI_CACHE` | `~/.cache` | explain (HF / Whisper / torch caches) |
| `ESPEAK_BUILD` | unset | explain |

## Usage

**Checkpoints.** See [`checkpoints/README.md`](checkpoints/README.md) for the expected layout.

**1. Train.** Hyper-parameters are module-level constants at the top of `detector/train.py`. The paper config is the default: 512 channels, kernel 5, cosine LR with warmup, 200 epochs, seed 1234. Checkpoints are written to `checkpoints/scheduler_cap512/`.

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

The scores are computed from the saved CAMs and alignments: the mean CAM of each segment, averaged over the occurrences of each phoneme so that frequent phonemes are not favored. Pass `--resume-from outputs/stats/utterance_data_full.pkl` to re-run the tests without re-reading every utterance.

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
  note      = {arXiv:2607.08586}
}
```

## Acknowledgements

This work was supported by the COMPROMIS project (ANR-22-PECY-0011) under France 2030.

## License

MIT. See [LICENSE](LICENSE).
