## New Metrics (Added August 2026)

The pipeline now computes several advanced metrics in addition to the primary classification metrics:

- **TTFT & ITL**: Time‑to‑first‑token and inter‑token latency (stored in `raw_results.csv`).
- **Energy per inference**: GPU power draw averaged over the inference call, and total energy in Joules (stored in `raw_results.csv`).
- **Calibration & AUC**: Expected Calibration Error (ECE), Brier Score, ROC‑AUC, and PR‑AUC. These appear in `run_metrics.csv` with `evaluation_level='calibration'`.
- **SOAR**: Structured Output Adherence Rate – the fraction of sensitive predictions that produced a valid category parse. Appears in `run_metrics.csv` with `evaluation_level='soar'`.
- **Length‑scaling analysis**: Records are bucketed by prompt token length; per‑bucket F1 and latency are computed, and a Spearman correlation between length and correctness is reported. Appears in `run_metrics.csv` with `evaluation_level='length_bucket'`.

All new metrics are optional and gracefully degrade if dependencies (e.g., `scikit-learn`, `nvidia-ml-py`) are missing.