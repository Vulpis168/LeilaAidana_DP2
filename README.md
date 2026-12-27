# DLC Assignment 2 — Operation Night Shift

Two deep-learning detectors for a SOC:
- **Part 1** — a character-level **CNN** that flags phishing URLs (+ TF-IDF baseline + red team)
- **Part 2** — an **LSTM** that flags anomalous HDFS log blocks (+ count baseline + order test)
- **Part 3** — a **handover tool** (`predict.py`) + forecast + CISO brief

Everything runs on a laptop CPU. All seeds are fixed to 42. The test split is used once.

## Folder layout
```
.
├── dlc_lib.py              # shared model classes + encoders (used by notebooks AND predict.py)
├── predict.py              # Part 3 scoring tool (command line)
├── part1_phishing.ipynb    # Part 1
├── part2_logs.ipynb        # Part 2
├── part3_handover.ipynb    # Part 3
├── redteam_urls.csv        # 10 hand-written attack/false-alarm URLs
├── requirements.txt
├── build_notebooks.py      # regenerates the three notebooks (optional)
├── smoke_test.py           # sanity check on synthetic data (optional, not submitted)
├── data/                   # <- put the datasets here (see data/PLACE_DATASETS_HERE.txt)
├── models/                 # checkpoints are written here when you run the notebooks
├── outputs/                # scored CSVs are written here
└── report/report_outline.md
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Datasets
Place them under `data/` exactly as described in `data/PLACE_DATASETS_HERE.txt`.
They are large and must **not** be included in the submission zip.

## Run order (important)
1. `part1_phishing.ipynb` → writes `models/cnn_url.pt`, `models/tfidf_url.joblib`, `outputs/redteam_scored.csv`
2. `part2_logs.ipynb` → writes `models/rnn_log.pt`, `models/count_log.joblib`, `outputs/test_blocks_sample.csv`
3. `part3_handover.ipynb` → runs `predict.py` on both files

Run all cells top to bottom (`Kernel → Restart & Run All`). Each takes ~10–20 min on CPU.

## Using the tool directly
```bash
python predict.py --input redteam_urls.csv            --model models/cnn_url.pt --output outputs/scored_urls.csv
python predict.py --input outputs/test_blocks_sample.csv --model models/rnn_log.pt --output outputs/scored_blocks.csv
```
The input needs a `url` column (URL model) or an `events` column (log model, space-separated
event IDs like `E5 E22 E5 E11`). Output adds `score` (0–1) and `alert` (0/1) using the
validation threshold saved in the checkpoint.

## Before you submit
- The notebooks ship **unexecuted**. Run them with the datasets in place so every cell has
  output and an execution counter (needed for the Appendix A screenshots).
- Fill in the `____` / "fill in" spots in the markdown cells and in `report/report_outline.md`
  with your own numbers.
- Zip as `DLC_A2_<TeamName>.zip` **without** `data/` contents and **without** the case pack.
  Keep models + baselines + thresholds under 50 MB total.

## Defence checklist (per student, in English, ~8 min)
- Be able to explain every line — especially the domain/block split, `pack_padded_sequence`,
  global max pooling, kernel size 5, and how the threshold is chosen on validation.
- Practise a live `predict.py` run and a one-part change (kernel size, `L`, `cell`, patience),
  rerun the cell, and say how the result should move.
