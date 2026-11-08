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
   python -c "import mne, numpy, scipy, matplotlib; print('All good')"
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
