# Project FOCUS: Project Context

**FOCUS** = *Framework for Observing Concentration Using Signals*. NeurotechUofT R&D, 2026–2027.
A wearable that reads EEG in real time and gives a small wrist vibration when it detects signs that the user is losing focus during desk work.

> Compiled from the Software subsystem's weekly meeting slides, its Workstreams doc in Drive, and the 2026–27 subsystem member role postings, and refreshed every Saturday morning (Toronto time). The copy in the team repo (`Documentation/PROJECT_FOCUS.md`) is regenerated on every refresh, so edits made there are overwritten. Post corrections in the group chat instead.
> Sections 1–7 hold durable facts, section 8 is the current status, and section 9 has one entry per meeting.

**Last updated:** 2026-12-05 (Toronto)

---

## 1. Project overview

- **Problem:** people lose focus while studying or writing and usually only notice after it's gone. Existing focus headsets are closed products with little evidence behind their scores.
- **Neuroscience basis:** EEG measures the brain's electrical activity through scalp sensors. Changes in theta, alpha and beta oscillations have been associated with attention and cognitive engagement. These signals are **not** perfect focus detectors and vary by person and task. Testing how well they work is part of the project.
- **What we're building:** a wearable that reads brain waves in real time and buzzes the wrist when it detects drift.
- **Goal for 2026–27:** a working prototype demoed in a controlled setting.
- **Target user:** students and desk workers, with a stated focus on people with ADHD (from the Hardware role spec).
- **Naming:** some team documents write "Project FORUS". That is a typo for **FOCUS**.

## 2. Organization & people

| Who | Role |
|---|---|
| Shrena Sribalan | Software Director, leads the Software subsystem meetings and posts the weekly slides |
| Co-President of Engineering, Project Managers (PMs) | Cross-subsystem leadership |
| Hardware / Software / Neuroscience Directors | Lead each subsystem |
| Dr. Taufik Valiante & Dr. Luka Milosevic (CRANIA Labs) | External reviewers at the Design Freeze |

**Subsystem ownership:**
- **Hardware** owns both ends of the loop: the EEG board (input) and the haptic wristband (output).
- **Software** owns the middle: clean the signal, then decide whether the user is drifting.
- **Neuroscience** decides which brain signals matter and how the system is tested.

**Software workstreams** (from the [Workstreams doc](https://docs.google.com/document/d/1hlz5dTGmBeWbD1fUnT3uVuyl2yzDqFFjiz5RUPNrkQA/edit) in Drive → Misc., last edited 2026-11-14; Miles is in both workstreams. Meeting #2 asked for roughly 4 Signal / 6 Detection):

| Workstream | Members | Scope |
|---|---|---|
| Signal Processing (5) | Alp, Krish, Thanika, Miles, Jerry | Clean messy EEG (blinks, jaw clenches), extract the patterns we care about. Fit: math, signals, NumPy |
| Detection & ML (6) | Miles, Haeun, Abigayle, Ian, Rayyan, Ibrahim | Decide focused vs distracted. Rules first, then ML. Fit: ML, stats, data |

## 3. Subsystem member role specs (2026–2027 membership postings)

These apply to all three roles:
- **Eligibility:** at least a 1st-year undergraduate in their program of study.
- **Commitment:** 3–5 hours/week, including the weekly team meeting and personal time. Directors can delegate and time can vary with project needs.
- **Mandatory meetings:** weekly subsystem meeting; twice-yearly general meeting (October 2026, February 2027); Design Freeze with Dr. Taufik Valiante & Dr. Luka Milosevic (CRANIA Labs). Exact dates TBD unless set in section 7.
- **Contact:** leadership@neurotechuoft.ca

### 3.1 Hardware Member
Collaborates with: Co-President of Engineering, PMs, Hardware Directors, Software and Neuroscience members.

Responsibilities:
- Integrate a consumer EEG headset into a wearable system architecture: power delivery, signal routing, mechanical mounting.
- Design and fabricate a physical feedback device (haptic wristband or focus lamp) that delivers real-time attention-state feedback without disrupting the user's task.
- Develop and test PCB designs for signal conditioning, power management, and wireless communication between the EEG headset, feedback device and host computer.
- Prototype and iterate on wearable form factors that stay comfortable through long study sessions.
- Test components and subsystems for signal integrity, latency and user experience under realistic conditions.

Qualifications: PCB design and circuit simulation (LTspice, KiCad or equivalent); microcontrollers (Arduino, ESP32) for sensor integration and wireless protocols; familiarity with EEG hardware, consumer EEG headsets or biosignal acquisition; mechanical prototyping, 3D printing, wearable form-factor design.

Not a fit if you prefer signal processing/ML over physical hardware, or theory over hands-on prototyping.

### 3.2 Software Member
Collaborates with: Co-President of Engineering, PMs, Software Directors, Hardware and Neuroscience members.

Responsibilities:
- Build real-time EEG signal-processing pipelines (artifact detection, filtering, feature extraction) tuned for attention-state classification.
- Train and validate ML models (SVM, neural networks) that classify EEG into attention states (focused vs. distracted) with scikit-learn, TensorFlow or PyTorch.
- Implement a low-latency feedback controller that detects attention drift and triggers the haptic/visual feedback device.
- Build a user-facing app that logs session data, plots attention curves and tracks performance over time.
- Integrate EEG streams, ML inference and feedback-device communication into one software architecture.

Qualifications: Python for data processing, signal analysis and ML; scipy.signal, numpy, time-frequency analysis; ML workflows (training, validation, cross-validation); interest in biosignal processing (EEG, EMG) or real-time embedded systems; comfort with noisy real-world data.

Not a fit if you prefer hardware design or neuroscience theory over coding, or finished datasets over real-time streaming pipelines.

### 3.3 Neuroscience Member
Collaborates with: Co-President of Engineering, PMs, Neuroscience Directors, Hardware and Software members.

Responsibilities:
- Review research on attention, EEG and neurofeedback to guide the project's scientific direction.
- Explore EEG patterns that may indicate attention changes and pass findings to Software.
- Research and help design attention-based tasks for testing the system.
- Help develop experimental procedures: session structure and how data is collected.
- Analyze and interpret experimental results: how well does the system detect attention changes?
- Turn neuroscience findings into practical design and testing decisions with Hardware and Software.

Qualifications: interest in attention, neuroscience, EEG or brain-computer tech; learning from and summarizing scientific literature; scientific reasoning (hypotheses, interpreting results, alternative explanations); interest in experimental design with human participants; explaining science to teammates from other backgrounds.

Not a fit if you prefer hands-on hardware/software over literature review and experimental design, or finished datasets over shaping which data gets collected.

## 4. System design (Software subsystem)

**Loop:** person doing a focus task → Hardware EEG board reads brain signals → Software cleans the signal (removes blinks etc.) → Software decides whether focus is drifting → Hardware wristband buzzes → person refocuses.

| Interface / parameter | Current plan (starting design, not locked) |
|---|---|
| Input from Hardware | EEG, **8 channels @ 250 Hz**, likely raw counts (from the sync with Hardware, Meeting #4). Custom EEG board confirmed at the Nov 15 concept review. Still open: data file template, sample counter, session length |
| Connection | USB first, then Bluetooth (BLE). The board only streams data (added in Meeting #4) |
| Windowing | **2 s windows, sliding every 0.5 s** |
| Update rate | Focus estimate updated every 0.5 s |
| Debounce | Buzz only if drift lasts several consecutive updates |
| Latency target | Buzz within about **2 s** of drift. Measured at the first test |
| Output to Hardware | We send "distracted" and the haptic wristband buzzes |
| Platform | Python in **Google Colab**, online (changed in Meeting #4; was Python on a laptop) |
| Data storage | Continuous checks, kept with the Colab work (added in Meeting #4) |
| Shared dataset | **Dots Task** (64 channels, 1000 Hz, 25 people, 7 GB; easiest labels; needs a 50 Hz notch). Backups: gradCPT, ROAMM (chosen in Meeting #4) |

**Detection plan** (to be tested and improved):
1. Turn raw signal into **theta (4–8 Hz), alpha (8–12 Hz), beta (13–30 Hz)** power.
2. **Rules first:** a personal focus score calibrated from a short baseline recording.
3. **ML alongside:** train simple models (logistic regression, LDA) on public data and compare them to the rules. Always report accuracy against chance.
4. Buzz only when drift persists across several updates.

**Signal → Detection handoff table** (`outputs/band_power_table.csv`). One row per 2 s window per channel. **Never rename these columns.** New columns go at the end, and Detection must be told in the chat.

| window_start | channel | theta | alpha | beta |
|---|---|---|---|---|
| seconds from start | channel name | power µV²/Hz, 4–8 Hz | 8–12 Hz | 13–30 Hz |

Labels file for Detection: `window_start, label` with `1 = focused`, `0 = distracted`. Labels come from task errors and reaction times in a dataset that has focused vs. distracted periods.

## 5. Code & data locations

**Repo:** `https://github.com/neurotechuoft/FOCUS` (private team repo). This document is published there as `Documentation/PROJECT_FOCUS.md`.

| Path | Purpose |
|---|---|
| `starter/requirements.txt` | mne, numpy, scipy, matplotlib, pandas, scikit-learn |
| `starter/week1_starter.py` | Week 1: load an OpenNeuro file (or download an example), plot 10 s raw EEG and band power → `week1_outputs/` |
| `signal_processing/clean_eeg.py` | Week 2 Signal: load, filter, artifact removal, 2 s/0.5 s windows, band power → `outputs/band_power_table.csv`. TODOs: bandpass, 60 Hz notch, threshold artifact method, ICA artifact method |
| `detection/focus_detector.py` | Week 2 Detection: features per window, rules score vs. ML (LogReg, LDA), scored against chance. TODO 1 labels, TODO 2 rules, TODO 3 ML. Random labels if `labels.csv` is missing (should give ~50%) |
| `.venv/` | Each person's own virtual environment, never committed (Windows: `.venv\Scripts\activate`) |

**Google Drive: "FOCUS Software"** (`1vdio3iTEqQ1w_PPqQMZqooaZnmy-FqJq`, owned by the Software Director, shared with the team):

| Folder / file | Drive ID | Contents |
|---|---|---|
| Meeting Slides/ | `1KTegHu_hVRWwxCZ6TLNNzvw56E4JwR0D` | Weekly deck, titled `YYYY/MM/DD \| Meeting #N` |
| Tasks/Week 1/ | `1uA1T2gdQU9JBvsb6wNa6q-bfhdueQDUX` | Week 1 starter-task write-ups |
| Tasks/Week 2/ | `1WoB3UPl2XSdMEduLqmJBnTfVcM31FCjC` | Week 2 write-ups |
| Misc./ | `183GigLLikmF6JxgpRFd5QYxD1kFqI1Ly` | Workstreams doc and Attendance sheet |
| Misc./Workstreams \| Software Subsystem Project FOCUS | `1hlz5dTGmBeWbD1fUnT3uVuyl2yzDqFFjiz5RUPNrkQA` | Google Doc: who is on each Software workstream (the source for section 2) |
| Misc./Attendance \| Project FOCUS \| Software Subsytem | `1bI5dKps_hynZECaGdev0veCxtq3_db2rDScF3yD1Hfs` | Google Sheet |

The **Lit Review Table** mentioned in the slides (it has a Papers tab, goal about 20 rows, and a Datasets tab where the shared dataset is logged) is not in this folder as of 2026-11-21. The shared dataset chosen in Meeting #4 is the **Dots Task** (backups: gradCPT, ROAMM). Meeting #3 points to a **shared-dataset brainstorm doc in Tasks → Week 3**.

## 6. Team rules & conventions

- **Meetings:** Saturdays, **4:00 pm Toronto time, 1 hour**, starting at "T-Time". In person (downtown) and online are meant to alternate; so far every Software meeting has been online (the final Meeting #4 deck lists Nov 28 as online, not Gerstein Library as first planned). The first in-person session is the Dec 7 design freeze at SS2111. Calendar invites go to utoronto.ca emails.
- **Meeting format:** 5 min updates · 10 min learn something together · 30 min workstream progress · 10 min blockers · 5 min action items.
- **Can't attend?** Give a heads-up in the group chat. Stuck? Post in the chat **before Saturday**.
- **GitHub:** all code lives in `neurotechuoft/FOCUS`. From Week 2 on: work on your own branch, open a pull request, and someone reviews it before merging. Nothing goes straight to main.
- **Never commit raw EEG data** (`.edf .bdf .set .fdt .vhdr .vmrk .eeg .fif`), plots (`week1_outputs/`, `outputs/`) or `.venv/`. Any data recorded from people later must stay private. A human pilot needs ethics approval.
- **Google Drive** holds task write-ups, paper summaries, meeting notes and docs. Code does not go there.
- **Group chat** is for questions, debugging, weekly updates, announcements and deadlines.
- **Expectations:** come to meetings or give a heads-up; hit agreed deadlines; ask early when stuck; write down what you did so others can build on it; document as we go, not just in April.
- **Handoff contract:** don't rename the band-power table columns (section 4).

## 7. Timeline & milestones

Tentative. It follows the project proposal. Latest status is from Meeting #5 (2026-12-05).

| Date | Milestone | Status (as of 2026-12-05) |
|---|---|---|
| Nov 7 | Kickoff, Software team onboarded | Done |
| Nov 15 | Initial concept review: leadership confirmed custom EEG board + haptic wristband. Software input: Python on a laptop, rules first with ML alongside | Done |
| Nov 21 | Week 2 subteam tasks check-in; 2 paper summaries each in the Lit Review Table (goal about 20 rows) | Done (reviewed in Meeting #3; 12 papers in the table by Meeting #4) |
| Nov 25 | ~~Signal sends Detection clean band power table v1~~ | Dropped (no longer in the revised Meeting #3 deck) |
| Nov 28 | Week 3 check-in; shared dataset chosen (**Dots Task**; backups gradCPT, ROAMM); first full run together; Dec 7 slides split (Meeting #4, online) | Done |
| Nov 30 (Mon) | Lit review complete: biomarkers and attention task picked, top 3 brain signals sent to Neuroscience. Feeds **Paper 1** | Past (late papers still accepted until Dec 7) |
| Dec 5 | Prototype + first detector, scaled down in Meeting #4 to **one recording, end to end**, pushed to GitHub before the meeting (hard deadline). Online rehearsal of the Dec 7 slides (Meeting #5) | Today; loose ends close by Mon Dec 7, 6 pm |
| Dec 7 (Mon) | **Cross-Subsystem Design Freeze: 6 pm, SS2111, in person, attendance mandatory** (arrive 5:50 pm). Hardware, Neuroscience and Software each show progress and winter goals are locked. Software presents 20–25 min, everyone their own slide | Up next |
| Dec 8 – Jan 3 | Break and exams. No software work, no new tasks until January | n/a |
| Jan 4–10 | Shared Colab notebook; everyone runs one recording end to end | Planned |
| Jan 11–24 | Signal: whole dataset cleaned. Detection: labels for everyone | Planned |
| Jan 25 – Feb 7 | Rules vs. LR vs. LDA, per person, each vs. chance | Planned |
| Feb 8 | Show our first accuracy at cross-subsystem meeting #3 (changed in Meeting #4; the earlier Jan 29 live-streaming date is no longer in the deck) | Planned |
| Feb 9–13 | Freeze the model before reading week. No work over reading week | Planned |
| Mar | V1 end to end: real-time detection + buzz. Midpoint review | Planned |
| Apr | Testing, refining, write-up. Pilot if ethics is approved | Planned |
| Oct 2026 / Feb 2027 | Twice-yearly general meetings | n/a |

**Meeting calendar** (Meeting #2 schedule, which replaces Meeting #1's; room added in Meeting #3):

| Date | Mode |
|---|---|
| Sat Nov 14 | Online |
| Sat Nov 21 | Online (changed from downtown) |
| Sat Nov 28 | Online (changed in Meeting #4; first planned for Gerstein Library, Room 2000) |
| Sat Dec 5 | Online, rehearsal of the Dec 7 design freeze slides |
| Mon Dec 7 | **6 pm, SS2111, in person:** Cross-Subsystem Design Freeze, mandatory |
| After | No meetings or tasks until January (break Dec 8 – Jan 3) |

## 8. Current status & open action items

*Rewritten on every sync. Reflects the newest deck: Meeting #5, 2026-12-05 (deck prepared before the meeting).*

**Phase:** rehearsal and loose ends before the **Cross-Subsystem Design Freeze on Mon Dec 7, 6 pm, SS2111 (in person, mandatory)**. No new tasks: exams come first, and nothing new starts until January (break Dec 8 – Jan 3). The shared dataset is the **Dots Task** and everything now runs in Google Colab.

**Open action items (everything in before Mon Dec 7, 6 pm):**
- [ ] **Your Dec 7 slide:** filled in, both guide boxes deleted. Owners: Shrena: Where software is at · Jerry: Our pipeline · Audrey: Cleaning the signal · Haeun: Handling blinks · Alp: Windows to features · Miles: Our dataset · Ian: Labels + rules score · Ibrahim: ML results · Rayyan: Asks for Hardware · Abbey: Asks for Neuro · Krish: January plan · Thanika: Mid Feb model goal.
- [ ] **Speaker notes:** written out, about 250 words (2–3 min per slide).
- [ ] **Dec 5 code:** pushed through a pull request (never straight to main). Signal: `clean_eeg.py` on one recording of the shared dataset, its `band_power_table.csv`, one before vs. after plot, blinks by threshold flag vs. ICA. Detection: focused/distracted labels, rules score and LR on that table, balanced accuracy and each class vs. chance.
- [ ] **Dataset trouble?** Switch to gradCPT or ROAMM and say so in the group chat.
- [ ] **Lit review:** your 2 papers in the Lit Review Table, if they aren't yet.
- [ ] **Mon Dec 7:** arrive at SS2111 by **5:50 pm** with a charged laptop and your speaker notes. Can't make it? Tell Shrena on Dec 5 so someone can present your slide (case by case only).
- [ ] **January (first week back, Jan 4–10):** shared Colab notebook; everyone runs one recording end to end.

**Open questions:** Which 3 brain signals were picked and sent to Neuroscience (not recorded in the decks)? What did the first end-to-end run score? Hardware interface still open: data file template, sample counter, session length. When does live streaming from the board start (the Jan 29 date is no longer in the plan)?

## 9. Meeting log

*One entry per meeting deck, newest first. Each entry is a summary, not a transcript. Open the source deck for full detail.*

### Meeting #5: 2026-12-05 (Sat), Online, rehearsal day
Source: [2026/12/05 | Meeting #5](https://docs.google.com/presentation/d/1aYgRoCGfQ0CbdbQQUvTB8NQKJYpsuIBTT6C_05IUv2Y/edit) · led by Shrena Sribalan

- **Agenda:** quick check-in, rehearse the Dec 7 slides, feedback, loose ends, design freeze.
- **No new tasks:** exams come first. This week is only practice and closing out what's open; nothing new until January.
- **Rehearsal (2 min each, timed, 30 s warning), run order:** Shrena: Where software is at → Jerry: Our pipeline → Audrey: Cleaning the signal → Haeun: Handling blinks → Alp: Windows to features → Miles: Our dataset → Ian: Labels + rules score → Ibrahim: ML results → Rayyan: Asks for Hardware → Abbey: Asks for Neuro → Krish: January plan → Thanika: Mid Feb model goal. Everyone presents from their own slide in the Dec 7 deck.
- **Loose ends, all due before Mon Dec 7, 6 pm:** slide filled in with both guide boxes deleted; speaker notes written out (about 250 words); Dec 5 code pushed through a pull request; your 2 lit review papers in if they aren't yet.
- **Dataset trouble?** Switch to gradCPT or ROAMM and say so in the group chat.
- **Design freeze logistics:** Mon Dec 7, 6 pm, SS2111, in person. Arrive 5:50 pm to set up. Bring a charged laptop and your speaker notes. Attendance mandatory; if you can't make it, tell Shrena today. Software presents 20–25 min, everyone their own slide.
- **Decisions:** no new work until January; Dec 7 run order fixed; gradCPT and ROAMM are the fallback datasets.

### Meeting #4: 2026-11-28 (Sat), Online
Source: [2026/11/28 | Meeting #4](https://docs.google.com/presentation/d/1Ps5Jhz0JufCFsDGOVBsxEzID9Q7PX3nhAvfs1rAXCPg/edit) · led by Shrena Sribalan

- *Entry rewritten from the deck's final version (edited during the meeting). The deck now lists the meeting as online; it was first planned for Gerstein Library.*
- **Hardware interface (from the sync with Hardware):** 8 channels, 250 Hz, likely raw counts; USB first, then Bluetooth (BLE); code runs in Google Colab and the board only streams data; we send "distracted" and the wristband buzzes; buzz within 2 s, measured at the first test; data storage is continuous checks kept with the Colab work. Still open: data file template, sample counter, session length.
- **Design freeze date set:** Cross-Subsystem Design Freeze on Mon Dec 7, 6 pm, SS2111, in person, attendance mandatory. Every subsystem shows progress and winter goals are locked. Software gets 20–25 min.
- **Winter plan (working model by mid Feb, no work over break or reading week, everything in Colab):** Dec 8 – Jan 3 break; Jan 4–10 shared Colab notebook, everyone runs one recording end to end; Jan 11–24 Signal cleans the whole dataset and Detection labels everyone; Jan 25 – Feb 7 rules vs. LR vs. LDA per person, each vs. chance; Feb 8 show first accuracy at cross-subsystem meeting #3; Feb 9–13 freeze the model.

- **Agenda:** Week 3 check-in, top 3 brain signals, pick our dataset, first run together, Dec 5 tasks + slides, action items.
- **Week 3 check-in (screen share, rough is fine):** Signal shows `clean_eeg()` on their data, a before vs. after plot and how many windows were dropped. Each Detection pair shows its labels rule, rules score, LR vs. LDA and how each did against chance. Check every Detection pair is filled.
- **Lit review (12 papers so far, closes Mon Nov 30):** alpha used in 12/12, theta 11/12, beta 10/12, delta 5/12, gamma 5/12. Alpha was the most useful single feature (Jin 2019); prefrontal theta alone beat all bands combined (Sahu 2024); per-person models worked while one model for everyone struggled (Dhindsa 2019, Lai 2024). Top 3 signals are picked today and sent to Neuroscience by Nov 30.
- **Shared dataset vote (in the chat; must have an attention task, focused vs. distracted labels, an events file, free):** MEMA (Shrena): 32 ch, 500 Hz, 20 people, but relaxing isn't distracted. Dots task (Thanika): 64 ch, 1000 Hz, 25 people, 7 GB, easiest labels, 50 Hz notch. gradCPT (Jerry): 64 ch, 5000 Hz, 28 people, 172 GB, too big for Colab. ROAMM (Haeun, Neuro): 64 ch, 2 kHz, 44 people, 47 GB, self-reported mind wandering. Two Neuroscience picks (auditory, 30 people; learning, 78): no focus labels ready. **Chosen: Dots Task. Backups: gradCPT, ROAMM.**
- **First run together (on screen share):** download one recording → `clean_eeg.py` makes `band_power_table.csv` → `focus_detector.py` with the table and `labels.csv` → read balanced accuracy and each class vs. chance. Goal: one real number on screen before leaving.
- **Dec 5 deliverables, scaled down to one recording end to end (the rest moves to January; HARD deadline, pushed to GitHub by Sat Dec 5 before the meeting, no extensions):** Signal: `clean_eeg.py` on one recording of the shared dataset, its `band_power_table.csv`, one before vs. after plot, blinks by threshold flag vs. ICA. Detection: focused/distracted labels, rules score and LR on that table, balanced accuracy and each class vs. chance. Anything more is a bonus.
- **Dec 7 slides, one per person, 2–3 min each from speaker notes:** Shrena: Where software is at; Jerry: Our pipeline; Audrey: Cleaning the signal; Haeun: Handling blinks; Alp: Windows to features; Miles: Our dataset; Ian: Labels + rules score; Ibrahim: ML results; Rayyan: Asks for Hardware; Abbey: Asks for Neuro; Krish: January plan; Thanika: Mid Feb model goal. Slide and notes due Sat Dec 5.
- **Action items:** Dec 5 work, slide and notes (hard deadline Dec 5); add your 2 papers by Mon Nov 30; switch to the shared dataset this week; branches and pull requests only.
- **Decisions:** shared dataset is the Dots Task; code runs in Google Colab; Dec 5 scope cut to one recording; one Dec 7 slide per person; design freeze is Mon Dec 7, 6 pm, SS2111; winter plan targets a working model by mid Feb (the earlier Jan 29 live-streaming date is gone from the deck).

### Meeting #3: 2026-11-21 (Sat), Online
Source: [2026/11/21 | Meeting #3](https://docs.google.com/presentation/d/1OaBhV9qLyRLYkK0GYQ_EL-avDLwjJozhRNAeDpwTRLg/edit) · led by Shrena Sribalan

- **Agenda:** Week 2 check-in, lit review, where we are, road to Dec 5, tasks for this week, action items.
- **Week 2 check-in (screen share, rough is fine):** Signal shows which filters are in `clean_eeg()`, which artifact method worked better and what % of windows were dropped. Detection shows what rule made the labels and Rules vs. LR vs. LDA against chance for each class. Shared dataset: which one, is it logged in the Datasets tab, does it have focused vs. distracted moments?
- **Lit review (closes Nov 30):** our input to Neuroscience on which brain signals and attention task FOCUS should use. Goal is 2 papers each, about 20 rows in the Papers tab, reviewed together, with a round on one thing your papers agree on. On Nov 28 we pull out which bands or ratios show up most, which tasks gave clean labels, and what accuracy people really reached, then **pick our top 3 brain signals together**.
- **Road to Dec 5:** Nov 21–28 each piece works on your own dataset and options go in the brainstorm doc; Nov 28 (in person) vote on the shared dataset, then a first run together; Dec 5 (online) prototype due with a one-page pipeline design and slides, then rehearsal; Dec 7 present to Hardware and Neuroscience. Until the vote, keep the exact band power table format.
- **Carried over from Meeting #2, now due Nov 28:** Signal builds `clean_eeg()` (bandpass, 60 Hz notch, blinks and jaw clenches), 2 s windows moving every 0.5 s, band power table in the shared format. Detection works out labels from task errors and reaction times, a rules-based focus score, then LR or LDA, accuracy against chance for each class.
- **New this week:** no shared dataset picked yet, so keep using your own and add options to the brainstorm doc in Tasks → Week 3. Signal: using both artifact methods together is fine, and the starter code is a starting point, not a limit. Detection: sign up for a pair (labels, rules or ML) in the group chat, first come first served, then message your partner.
- **Rule reminder:** everyone uses their own branch and a pull request. Nothing goes straight to main.
- **Questions raised:** Hardware interface: how much data does the device send? Delay and timing requirements?
- **Decisions:** shared dataset voted on Nov 28; top 3 brain signals picked Nov 28; Detection works in pairs. (An earlier version of this deck set a Nov 25 deadline for clean table v1; the revised deck dropped it.)

### Meeting #2: 2026-11-14 (Sat), Online
Source: [2026/11/14 | Meeting #2](https://docs.google.com/presentation/d/1b-TDO6kwHgLwWZS_zocC2_kVz3Fv-4m6-uWqOE45TW8/edit) · led by Shrena Sribalan

- **Schedule change:** Nov 21 is now online. The first in-person meeting moves to **Sat Nov 28, downtown** (still 4:00 pm; room later confirmed as Gerstein Library, Room 2000 in Meeting #3). Dec 5 is online, and meetings keep alternating after that.
- **Week 1 check-in:** each member shares their OpenNeuro dataset (sampling rate, channels), their band power plot, and what was hard. Late Week 1 docs go in Drive → Tasks → Week 1.
- **Team balance:** Signal Processing has 2 people (Alp, Krish) and Detection & ML has 8. The lead asked for volunteers to move to Signal, aiming for about 4/6. Reason: everything Detection builds runs on clean signals, and the prototype is due Dec 5.
- **Proposal timeline:** Kickoff done; concept review Nov 15 (custom EEG board + haptic wristband confirmed); lit review Nov 30 (biomarkers + attention task picked, feeds Paper 1); prototype Dec 5 (both pieces on public data + one-page pipeline design + slides, rehearse Dec 5); design freeze Dec 7.
- **How the teams connect:** one shared public dataset → Signal cleans it and cuts 2 s windows → **band power table** (`window_start, channel, theta, alpha, beta`) is the handoff → Detection runs rules, then ML → focused/distracted.
- **Tasks until Nov 21:** see section 8.
- **Decisions:** Nov 21 moved online; the handoff table schema is fixed; Detection starts now on rough band power instead of waiting for Signal.

### Meeting #1: 2026-11-07 (Sat), Software Subsystem Kickoff
Source: [2026/11/07 | Meeting #1](https://docs.google.com/presentation/d/17RPv3oggn_1foBsw6W-WEiEvWNHZWV1CeTYOJwfMMoc/edit) · led by Shrena Sribalan

- **Intros:** name, year and program; motivation; languages and tools used.
- **Project framing:** real-time EEG neurofeedback for desk work. Problem, neuroscience basis and goal as in section 1.
- **Ownership:** Software owns the middle of the loop, Hardware both ends, and Neuroscience decides what gets measured.
- **Starting design:** EEG target 8 ch @ 250 Hz; 2 s chunks, estimate every 0.5 s, buzz only on sustained drift, buzz within about 2 s; Python on a laptop.
- **Detection plan:** band power → personal baseline rules → ML on public data compared to rules → debounced buzz.
- **Workstreams:** Signal Processing and Detection & ML, formed after a shared starter sprint.
- **Starter tasks (due Nov 14):** set up Python, VS Code and the repo; load an OpenNeuro dataset with MNE and plot 10 s raw EEG; run `starter/week1_starter.py` for theta, alpha and beta power; read one EEG/attention or neurofeedback paper and summarize it in 2–3 sentences. Submit in Drive → Tasks → Week 1.
- **Repo onboarding:** accept the GitHub invite to `neurotechuoft/FOCUS`, clone it, `pip install -r starter/requirements.txt`, run the starter script.
- **Year plan:** Nov onboarding + research; Dec practice on public data + signal-processing prototype + design locked Dec 3–7 (exams from Dec 9); Jan–Feb first detector (live streaming in Jan, rules + ML in Feb); Mar V1 end to end + midpoint review; Apr testing + write-up + pilot if ethics is approved.
- **Meetings:** Saturdays 4:00 pm, 1 h, alternating in person and online. The original calendar (Nov 21 downtown) was superseded by Meeting #2.
- **How we work:** GitHub (branch + PR + review), Drive (write-ups, summaries, notes), group chat (questions, updates).
- **Action items:** send your Google email (Drive access) and GitHub username (repo invite); choose a workstream; finish the starter tasks by Nov 14; confirm Saturday 4 pm works.
