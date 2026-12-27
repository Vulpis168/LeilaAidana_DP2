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
└── report/
    ├── DLC_A2_report_DRAFT.docx              # editable report (all numbers + screenshots)
    └── DLC_A2_Leila_and_Aidana_report.pdf   # exported PDF for submission
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
On Windows PowerShell, if activation is blocked ("running scripts is disabled"), run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (affects only that terminal),
or just install with `.venv\Scripts\python.exe -m pip install -r requirements.txt` and select
the `.venv` as the notebook kernel.

## Datasets
Place them under `data/` exactly as described in `data/PLACE_DATASETS_HERE.txt`.
They are large and must **not** be included in the submission zip.

## Run order (already executed — re-run only to reproduce)
1. `part1_phishing.ipynb` → writes `models/cnn_url.pt`, `models/tfidf_url.joblib`, `outputs/redteam_scored.csv`
2. `part2_logs.ipynb` → writes `models/rnn_log.pt`, `models/count_log.joblib`, `outputs/test_blocks_sample.csv`
3. `part3_handover.ipynb` → runs `predict.py` on both files

The notebooks already contain their outputs. To reproduce, place the datasets (below) and run
all cells top to bottom (`Kernel → Restart & Run All`); parts 1 and 2 take ~10–20 min on CPU.

## Using the tool directly
```bash
python predict.py --input redteam_urls.csv            --model models/cnn_url.pt --output outputs/scored_urls.csv
python predict.py --input outputs/test_blocks_sample.csv --model models/rnn_log.pt --output outputs/scored_blocks.csv
```
The input needs a `url` column (URL model) or an `events` column (log model, space-separated
event IDs like `E5 E22 E5 E11`). Output adds `score` (0–1) and `alert` (0/1) using the
validation threshold saved in the checkpoint.

## Before you submit
- The notebooks are **already executed** — every cell has its output and execution counter (used
  for the Appendix A screenshots), and the markdown cells contain the finished answers.
- The report is in `report/` with all numbers and the 19 Appendix A screenshots filled in; add
  your commit hashes in Appendix B and confirm the AI-disclosure line before submitting.
- Zip as `DLC_A2_Leila_and_Aidana.zip` **without** the `data/` contents and **without** the case
  pack. Keep models + baselines + thresholds under 50 MB total (currently ~33 MB).

## Defence checklist (per student, in English, ~8 min)
- Be able to explain every line — especially the domain/block split, `pack_padded_sequence`,
  global max pooling, kernel size 5, and how the threshold is chosen on validation.
- Practise a live `predict.py` run and a one-part change (kernel size, `L`, `cell`, patience),
  rerun the cell, and say how the result should move.
