# Detector checkpoints

Checkpoints are not tracked in git. `detector/train.py` writes them to `checkpoints/`:

- `CM_best.pt`: lowest EER on the 10% dev subset monitored during training
- `CM_last.pt`: most recent epoch

To use a checkpoint stored elsewhere, set `CM_CKPT=/path/to/CM_best.pt`.

Each file stores the back-end weights (`cm_state`), the optimizer state (`opt_state`), the epoch, and the training config. The frozen WavLM Base+ front end is loaded separately from Hugging Face (`microsoft/wavlm-base-plus`).
