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
├── new_urls.csv            # small example input for predict.py (URLs)
├── new_blocks.csv          # small example input for predict.py (log blocks)
├── data/                   # not included: put the datasets here (see Datasets)
├── models/                 # checkpoints are written here when you run the notebooks
├── outputs/                # scored CSVs are written here
└── report/
    └── DLC_A2_Leila_and_Aidana_report.pdf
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
The datasets are not included. Download them and place them like this:
- [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) → `data/PhiUSIIL_Phishing_URL_Dataset.csv`
- [Loghub HDFS_v1](https://zenodo.org/records/8196385) → `data/HDFS_v1/preprocessed/` with `Event_traces.csv`, `anomaly_label.csv` and `HDFS.log_templates.csv`

## Run order (already executed — re-run only to reproduce)
1. `part1_phishing.ipynb` → writes `models/cnn_url.pt`, `models/tfidf_url.joblib`, `outputs/redteam_scored.csv`
2. `part2_logs.ipynb` → writes `models/rnn_log.pt`, `models/count_log.joblib`, `outputs/test_blocks_sample.csv`
3. `part3_handover.ipynb` → runs `predict.py` on both files

The notebooks already contain their outputs. To reproduce, place the datasets (see above) and run
all cells top to bottom (`Kernel → Restart & Run All`); parts 1 and 2 take ~10–20 min on CPU.

## Using the tool directly
```bash
python predict.py --input redteam_urls.csv            --model models/cnn_url.pt --output outputs/scored_urls.csv
python predict.py --input outputs/test_blocks_sample.csv --model models/rnn_log.pt --output outputs/scored_blocks.csv
```
The input needs a `url` column (URL model) or an `events` column (log model, space-separated
event IDs like `E5 E22 E5 E11`). Output adds `score` (0–1) and `alert` (0/1) using the
validation threshold saved in the checkpoint.
