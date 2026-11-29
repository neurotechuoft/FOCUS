# Project FOCUS · Software

Real-time EEG neurofeedback for desk work. NeurotechUofT R&D, 2026–27.

## Setup (do this once)

1. Clone the repo
   ```bash
   git clone https://github.com/neurotechuoft/FOCUS.git
   cd FOCUS
   ```

2. (Recommended) Make a virtual environment so packages don't clash with your other projects
   ```bash
   python -m venv .venv
   ```
   Then turn it on:
   - Mac/Linux: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`

3. Install the packages
   ```bash
   pip install -r starter/requirements.txt
   ```

4. Check it worked
   ```bash
   python -c "import mne, numpy, scipy, matplotlib, pandas, sklearn; print('All good')"
   ```

On a Mac, if `python` isn't found, use `python3` instead.

## Week 1 starter script

Run it on an EEG file you downloaded from OpenNeuro (.edf, .bdf, .set, .vhdr or .fif):
```bash
python starter/week1_starter.py path/to/your_file.edf
```

No file yet? Run it with nothing after the name and it downloads a small example recording:
```bash
python starter/week1_starter.py
```

It prints your dataset info (sampling rate, channels, length) and saves two plots in a `week1_outputs/` folder:
- `raw_eeg_10s.png`: 10 seconds of raw EEG
- `band_power.png`: theta, alpha and beta power

Put the printed info and both plots in your Week 1 Google Doc (Drive → Tasks → Week 1).

## What doesn't go on GitHub

The `.gitignore` file keeps these out of the repo automatically, so you don't need to do anything:
- `week1_outputs/` (your plots go in Drive, not here)
- `.venv/` (everyone makes their own)
- `outputs/`, `data/` (downloads), `sessions/` and `profiles/` (real-time runs), `*.joblib` models
- Downloaded EEG data and Python cache files

Never commit raw EEG data files. They're big, and later on any data we record from people has to stay private.

## How we work

- **Code** lives here. From Week 2 on, work on your own branch and open a pull request.
- **Write-ups, paper summaries and notes** go in Google Drive.
- **Questions** go in the group chat. Stuck? Post before Saturday.

## Week 2 (due Sat Nov 21)

Get the latest code first: `git pull`, or download the ZIP again. Then install the two new packages:

```
pip install -r starter/requirements.txt
```

### Signal Processing: `signal_processing/clean_eeg.py`

```
python signal_processing/clean_eeg.py path/to/your_file.edf
```

It saves `outputs/band_power_table.csv`, which Detection uses. Loading, the 2 s windows and band power already work. Your TODOs are the bandpass filter, the 60 Hz notch, and two artifact methods (a simple threshold and ICA). Compare the two and write down what worked.

### Detection & ML: `detection/focus_detector.py`

```
python detection/focus_detector.py outputs/band_power_table.csv labels.csv
```

Run Signal's script first to get the table. It works on uncleaned data already. With no `labels.csv` it uses random labels so you can check everything runs, and every score should be close to 50%. Pairs: labels (TODO 1), rules (TODO 2), ML (TODO 3).

### The handoff table

One row per 2 s window per channel. Don't rename these columns:

| window_start | channel | theta | alpha | beta |
|---|---|---|---|---|
| seconds from start | channel name | power in uV^2/Hz, 4 to 8 Hz | 8 to 12 Hz | 13 to 30 Hz |

### Everyone

Add 2 paper summaries to the Lit Review Table in Drive by Nov 21. The first tab shows what a summary should look like.

## Dec 5: one recording, end to end

Shared dataset: **OpenNeuro ds006768, Multiple Object Monitoring** (64 ch, 1000 Hz, recorded on 50 Hz mains, CC0). People watch dots move and press when a target dot crosses a line, so every trial has an outcome and a reaction time. Our labels rule is written at the top of `detection/make_labels.py`. In short: a fast hit or a correct "no press" is focused; a miss, a late or early press, a false alarm, or a hit slower than your own mean + 1 SD is distracted. `--lapse-only` is stricter: only misses and late presses count as distracted.

### The first run in one command

This downloads one recording (about 31 MB), cleans it, makes the band power table, makes `labels.csv` and runs the detector:

```
python pipeline/first_run.py --dataset ds006768 --subject 24 --run 04
```

Already have the dataset? Add `--bids-root path/to/ds006768`. The power-line frequency is read from the dataset's sidecar file, so the notch is 50 Hz here without you setting it. Results go in `outputs/ds006768_sub-24/task-MOM_run-04/`. The script says how many windows it dropped and why, then prints one table: Rules, Rules + debounce, LR and LDA, each with balanced accuracy, each class vs chance, and p, followed by the features that did the work.

Other pieces you can run on their own:

```
python pipeline/fetch_openneuro.py ds006768 24 --run 04 --dry-run       # list files and sizes, download nothing
python detection/make_labels.py path/to/sub-24_task-MOM_run-04_events.tsv --out labels.csv
python detection/cross_run_eval.py outputs/ds006768_sub-24              # train on some runs, test on a held-out run
```

### Detection options (`focus_detector.py` and `first_run.py`)

| option | what it does |
|---|---|
| `--rule-feature engagement` | rules score: `engagement` (higher = focused), `theta_beta` or `alpha_beta` (higher = less focused) |
| `--baseline-seconds 60` | the rules score's personal baseline: the first 60 s of clean windows (120 at the 0.5 s step), see below |
| `--debounce 3` | "distracted" only after K distracted windows in a row, like the wristband |
| `--channels regions` | ML features per head region (`each` = every channel) instead of the average |
| `--smooth 4` | average the ML features over the last N windows |
| `--permutations 200` | chance test: labels slid in time and the models re-run; `0` skips it |

The rules score is personal: each window is compared with the median and spread (MAD) of this person's baseline, the first 60 s of clean windows of the recording. If the artifact step threw out part of the first minute, the baseline carries on past it until it has 60 s of clean data, so a few scraps left at the very start can't stand in for a whole minute. (In ds006768 sub-24 run-05, everything from 4 s to 72 s was dropped while the amplifier settled, so the baseline runs from 2.5 s to 133.5 s.) A recording with less than 60 s of clean windows uses all of them, and says so. The detector prints which windows its baseline used. Live calibration uses every clean calibration window instead.

Chance is measured, not assumed. Windows overlap, so the cross-validation uses blocks of time in order (no shuffling) and leaves a gap around each test block. The rules threshold is fixed in advance (0 = your own baseline). `outputs/rules_threshold.png` is only a diagnostic: picking the threshold from it would be grading the rule on the answers you tuned it with.

## Real-time path (`realtime/`)

This is the live loop from the software design: Acquisition → RT-SP → focus detector → feedback controller → wristband. Until the hardware exists it runs on recorded EEG ("file replay"). It calibrates on one recording, then plays another through the real-time code faster than real time, processing it exactly as a live session would: 8 channels at 250 Hz, a new result every 0.5 s, and a buzz only after K = 3 drifting updates in a row, then a 60 s cooldown.

```
# calibrate on run 03, then "live" on run 04, scored against run 04's labels
python -m realtime.replay run-04_eeg.edf --calib-file run-03_eeg.edf --calib-seconds 0 --line-freq 50 --labels labels.csv
# train a first LR model from labelled calibration windows
python -m realtime.replay run-04_eeg.edf --calib-file run-03_eeg.edf --calib-seconds 0 --calib-labels run-03_labels.csv --scorer lr --labels labels.csv --line-freq 50
```

Other options: `--k 3`, `--cooldown 60`, `--snooze 300`, `--realtime` (1× speed; type `d` + Enter to dismiss a buzz), `--user-id` (a pseudonym, never a name), `--drop-prob 0.01` (simulate lost packets), `--save-raw` (consented recordings only).

Blinks: there is no live ICA. With `--blink-policy auto` (the default), calibration measures how many windows blink-skipping would throw away. If it's more than 30%, calibration fits one fixed 8×8 cleaning matrix from ICA, and RT-SP applies it to every sample. Blinks are still counted, in the `blinks` column. On ds006768 sub-24 (about 28 blinks a minute), this took windows skipped for blinks from 80% to 0%.

It reuses `clean_eeg.py` (window grid, bands, table columns, eye-component rule) and `focus_detector.py` (`to_features`, the rules baseline and `make_models`), so live and offline scores can't drift apart. Real-time I-3 rows add two columns at the end, `quality` and `blinks`; the offline `band_power_table.csv` keeps its five. `SerialSource` and `SerialWristband` need `pip install pyserial` and a device, so they aren't tested yet.

Each run saves a new profile version in `profiles/<user_id>/vN/` and a session folder `sessions/<user_id>/<session_id>/` with `features.csv` (I-3), `scores.csv` (I-4), `events.csv`, `latency.csv` (the six timestamps t0 to t5 for each buzz), `meta.json`, `report.json` and `summary.png`. Both folders are ignored by git, so never force-add them.

The interface names (I-1 to I-7) match the software design doc. The headset packet layout (I-1) and the wristband link are placeholders until Hardware confirms them.

## Dashboard: run the pipeline and see detector vs labels

A local web page that runs the two commands above for you and shows how the detector's calls compare with the real focused/distracted labels, window by window.

```
pip install -r starter/requirements.txt -r dashboard/requirements.txt
streamlit run dashboard/app.py        # opens http://localhost:8501, on this computer only
```

1. **Sidebar · 1 Data:** pick a dataset (ds006768, or "Custom recording" for any EEG file), type the folder it is in (default `data/<dataset>`), then pick a subject and run. Folder empty? The page can list the files on OpenNeuro with their sizes, and downloads only after you confirm.
2. **Sidebar · 2 Pipeline:** tick **Offline detector** (`pipeline/first_run.py`) and/or **Real-time replay** (`python -m realtime.replay`, calibrated on another run), set the options, press **Run**. The exact commands are shown, and the log streams in the page.
3. **Read the tabs:**
   - **Summary vs chance:** balanced accuracy of each model against its own measured chance level, with p.
   - **Timeline:** true label, detector score, predicted label and right/wrong for every 2 s window on one time axis (drag to pan, scroll to zoom).
   - **Signal:** θ/α/β per channel and which windows the artifact step dropped, and why.
   - **Real-time session:** coverage, buzzes, false alarms per hour, drift → buzz delay and the t0 to t5 latency steps.
   - **Across runs:** train on the other runs, test on each one.
   - **History:** reopen any past run or session without re-running it.

   At live speed (1× or 4×) a Live monitor updates every second.

Already-processed runs in `outputs/` show up straight away. Runs made before `predictions.csv` existed need one more Run (tick "Reuse this run's band power table" and it takes about 15 s) before the Timeline can draw them. The dashboard only reads data folders. Its results go to `outputs/`, `sessions/` and `profiles/`, which git ignores. All its logic is in `dashboard/data.py` (no Streamlit), so it is tested without a browser.

## Tests and CI

Run the same checks as CI from the repo folder before you push:

```
pip install -r requirements-dev.txt
ruff check .          # real bugs only (syntax errors, undefined names), never style
python -m pytest      # 1 to 3 minutes, uses fake recordings only, downloads nothing
```

Every pull request, into any branch, and every push to `main` or `miles/unstable` runs the **CI** workflow on GitHub. It has four checks: `lint` (the ruff check), then the whole test suite as `tests (ubuntu-latest, 3.11)`, `tests (ubuntu-latest, 3.13)` and `tests (windows-latest, 3.12)`. Merge only when every check is green.

The tests protect:
- the cleaning steps and band power table (`tests/test_clean_eeg.py`);
- the detector's loading, features and honest scoring (`tests/test_focus_detector.py`);
- the table format both scripts agree on (`tests/test_handoff_contract.py`);
- the labels rule, the events-vs-EEG clock fix and safe downloads (`tests/test_labels_and_pipeline.py`);
- the real-time loop (`tests/test_realtime_*.py`);
- the dashboard's folder scanning, run commands and result readers (`tests/test_dashboard_data.py`);
- that no EEG data, private folders, personal paths or emails get into the repo (`tests/test_repo_hygiene.py`).

Adding a module? Add `tests/test_<module>.py` in the same pull request.
