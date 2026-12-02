# Data Directory Guide

This directory contains ready-to-run raw fiber photometry recordings and compact 10 Hz behavioral tracking streams for immediate Google Colab and local execution, plus instructions for full 60 Hz archives:

1. **Raw Dual-Channel Photometry CSVs (`data/photometry/{Young|Old}/Fluorescence_{Mouse_ID}.csv`, 17.1 MB total):**
   - Full 30 Hz raw recordings extracted directly from `Data_2.zip`.
   - Columns: `TimeStamp`, `Events`, `CH1-410`, `CH1-470`, `CH2-410`, `CH2-470`
   - `CH1`: Left Medial Amygdala (`470 nm` calcium signal, `410 nm` isosbestic control)
   - `CH2`: Right Medial Amygdala (`470 nm` calcium signal, `410 nm` isosbestic control)
   - `Events`: Behavioral onset/offset timestamps (`Social_Start`, `Social_End`, `Non-Social_Start`, `Non-Social_End`)

2. **Compact Behavioral Tracking CSVs (`data/tracking_10hz/{Young|Old}/tracking_{Mouse_ID}.csv`, 7.0 MB total):**
   - Downsampled (10 Hz) arena kinematics paired with full 60 Hz cumulative path distance (`cum_dist_60hz_px`) from `results_social/`.
   - Columns: `video_time_sec`, `x_px`, `y_px`, `speed_px_sec`, `compartment`, `compartment_stimulus`, `cum_dist_60hz_px`
   - Arena compartments: `Novel Mouse`, `Middle`, `Object`

3. **Full Local Archives (Optional for Full 60 Hz Pipeline Scripts):**
   - Place `Data_2.zip` and `results_social/` in `./data/` or `~/Downloads/` (or pass `--raw_zip` and `--tracking_dir` to `python run_all.py`).
