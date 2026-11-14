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
