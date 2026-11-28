# Project FOCUS: Project Context

**FOCUS** = *Framework for Observing Concentration Using Signals*. NeurotechUofT R&D, 2026–2027.
A wearable that reads EEG in real time and gives a small wrist vibration when it detects signs that the user is losing focus during desk work.

> Compiled from the Software subsystem's weekly meeting slides, its Workstreams doc in Drive, and the 2026–27 subsystem member role postings, and refreshed every Saturday morning (Toronto time). The copy in the team repo (`Documentation/PROJECT_FOCUS.md`) is regenerated on every refresh, so edits made there are overwritten. Post corrections in the group chat instead.
> Sections 1–7 hold durable facts, section 8 is the current status, and section 9 has one entry per meeting.

**Last updated:** 2026-11-28 (Toronto)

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
| Input from Hardware | EEG, target **8 channels @ 250 Hz**. Final specs depend on Hardware (custom EEG board confirmed at the Nov 15 concept review) |
| Windowing | **2 s windows, sliding every 0.5 s** |
| Update rate | Focus estimate updated every 0.5 s |
| Debounce | Buzz only if drift lasts several consecutive updates |
| Latency target | Buzz within about **2 s** of drift |
| Output to Hardware | A signal telling the haptic wristband to buzz |
| Platform | **Python on a laptop** to start |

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

The **Lit Review Table** mentioned in the slides (it has a Papers tab, goal about 20 rows, and a Datasets tab where the shared dataset is logged) is not in this folder as of 2026-11-21. Meeting #3 points to a **shared-dataset brainstorm doc in Tasks → Week 3**.

## 6. Team rules & conventions

- **Meetings:** Saturdays, **4:00 pm Toronto time, 1 hour**, starting at "T-Time". In person (downtown; Nov 28 is **Gerstein Library, Room 2000, 2nd floor**) and online alternate. In person, demos are shown by plugging into the room's TV. Calendar invites go to utoronto.ca emails.
- **Meeting format:** 5 min updates · 10 min learn something together · 30 min workstream progress · 10 min blockers · 5 min action items.
- **Can't attend?** Give a heads-up in the group chat. Stuck? Post in the chat **before Saturday**.
- **GitHub:** all code lives in `neurotechuoft/FOCUS`. From Week 2 on: work on your own branch, open a pull request, and someone reviews it before merging. Nothing goes straight to main.
- **Never commit raw EEG data** (`.edf .bdf .set .fdt .vhdr .vmrk .eeg .fif`), plots (`week1_outputs/`, `outputs/`) or `.venv/`. Any data recorded from people later must stay private. A human pilot needs ethics approval.
- **Google Drive** holds task write-ups, paper summaries, meeting notes and docs. Code does not go there.
- **Group chat** is for questions, debugging, weekly updates, announcements and deadlines.
- **Expectations:** come to meetings or give a heads-up; hit agreed deadlines; ask early when stuck; write down what you did so others can build on it; document as we go, not just in April.
- **Handoff contract:** don't rename the band-power table columns (section 4).

## 7. Timeline & milestones

Tentative. It follows the project proposal. Latest status is from Meeting #4 (2026-11-28).

| Date | Milestone | Status (as of 2026-11-28) |
|---|---|---|
| Nov 7 | Kickoff, Software team onboarded | Done |
| Nov 15 | Initial concept review: leadership confirmed custom EEG board + haptic wristband. Software input: Python on a laptop, rules first with ML alongside | Done |
| Nov 21 | Week 2 subteam tasks check-in; 2 paper summaries each in the Lit Review Table (goal about 20 rows) | Done (reviewed in Meeting #3; 12 papers in the table by Meeting #4) |
| Nov 25 | ~~Signal sends Detection clean band power table v1~~ | Dropped (no longer in the revised Meeting #3 deck) |
| Nov 28 | Week 3 subteam tasks due; vote on the shared dataset; first full run together (in person); pick top 3 brain signals for Neuroscience; split the Dec 7 slides | Today (Meeting #4) |
| Nov 30 (Mon) | Lit review complete: biomarkers and attention task picked, top 3 brain signals sent to Neuroscience. Feeds **Paper 1** | Monday |
| Dec 5 | Prototype + first detector: both pieces working on public data, pushed to GitHub before the meeting (**hard deadline, no extensions**), a one-page pipeline design, and each owner's Dec 7 slide filled in. Online rehearsal Dec 5 | Next week |
| Dec 3–7 | **System design freeze** (Dec 7): present to Hardware and Neuroscience, set winter goals | Up next |
| Dec 9 on | Exams | n/a |
| Jan 29 | Live streaming (date added in Meeting #4, winter goals slide) | Planned |
| Feb 8 | Demo (date added in Meeting #4, winter goals slide). First focus detector: simple rules + ML | Planned |
| Mar | V1 end to end: real-time detection + buzz. Midpoint review | Planned |
| Apr | Testing, refining, write-up. Pilot if ethics is approved | Planned |
| Oct 2026 / Feb 2027 | Twice-yearly general meetings | n/a |

**Meeting calendar** (Meeting #2 schedule, which replaces Meeting #1's; room added in Meeting #3):

| Date | Mode |
|---|---|
| Sat Nov 14 | Online |
| Sat Nov 21 | Online (changed from downtown) |
| Sat Nov 28 | **Downtown, Gerstein Library, Room 2000 (2nd floor)**, first in-person meeting. Bring your laptop with your code |
| Sat Dec 5 | Online, rehearsal of the Dec 7 design freeze slides |
| After | Keeps alternating online / in person |

## 8. Current status & open action items

*Rewritten on every sync. Reflects the newest deck: Meeting #4, 2026-11-28 (deck prepared before the meeting; outcomes such as the dataset vote are not in it).*

**Phase:** one week to the Dec 5 prototype. At Meeting #4 (in person) the team votes on one shared dataset, does its first end-to-end run together, picks the top 3 brain signals, and splits the Dec 7 design freeze slides. After today everyone works on the same data.

**Open action items:**
- [ ] **Signal Processing (hard deadline Sat Dec 5, pushed to GitHub before the meeting):** `clean_eeg.py` running on the shared dataset; `band_power_table.csv` for every recording; one before vs. after plot; how many windows got dropped and why.
- [ ] **Detection & ML (hard deadline Sat Dec 5, pushed to GitHub before the meeting):** labels for focused vs. distracted; rules score vs. LR vs. LDA in one table; balanced accuracy and each class vs. chance; which features did the work.
- [ ] **Dec 7 slide owners (fill in your slide by Sat Dec 5, hard deadline; swap with someone if needed):** Our pipeline: Jerry, Audrey, Alp · Signal results: Miles, Haeun · ML results: Ian, Ibrahim · What we need (asks for Hardware and Neuroscience): Rayyan, Abbey · Winter goals (live streaming Jan 29, demo Feb 8): Krish, Thanika.
- [ ] **Everyone who hasn't yet:** add your 2 papers to the Lit Review Table by **Mon Nov 30**.
- [ ] **Top 3 brain signals** to Neuroscience by **Nov 30**.
- [ ] **Everyone:** switch to the shared dataset this week.
- [ ] **Everyone:** your own branch and a pull request. No pushing straight to main.
- [ ] **Next meeting Sat Dec 5, online:** rehearse the Dec 7 design freeze slides together.

**Open questions:** Which dataset won the vote (MEMA was the listed option; its "relaxing" condition isn't the same as distracted)? Which 3 brain signals were picked? What did the first end-to-end run score? Per-person models vs. one model for everyone (the papers found per-person models worked better). Hardware interface: how much data does the device send, and what are the delay and timing requirements (raised in Meeting #3)?

## 9. Meeting log

*One entry per meeting deck, newest first. Each entry is a summary, not a transcript. Open the source deck for full detail.*

### Meeting #4: 2026-11-28 (Sat), Downtown, Gerstein Library, Room 2000 (first in-person meeting)
Source: [2026/11/28 | Meeting #4](https://docs.google.com/presentation/d/1Ps5Jhz0JufCFsDGOVBsxEzID9Q7PX3nhAvfs1rAXCPg/edit) · led by Shrena Sribalan

- **Agenda:** Week 3 check-in, top 3 brain signals, pick our dataset, first run together, Dec 5 tasks + slides, action items.
- **Week 3 check-in (plug into the TV, rough is fine):** Signal shows `clean_eeg()` on their data, a before vs. after plot and how many windows were dropped. Each Detection pair shows its labels rule, rules score, LR vs. LDA and how each did against chance. Check every Detection pair is filled.
- **Lit review (12 papers so far, closes Mon Nov 30):** alpha used in 12/12, theta 11/12, beta 10/12, delta 5/12, gamma 5/12. Alpha was the most useful single feature (Jin 2019); prefrontal theta alone beat all bands combined (Sahu 2024); per-person models worked while one model for everyone struggled (Dhindsa 2019, Lai 2024). Top 3 signals are picked today and sent to Neuroscience by Nov 30.
- **Shared dataset vote:** must have EEG during an attention task, a way to tell focused vs. distracted, an events file with timings, and be free to download. Listed option: MEMA (public, 20 people, 32 channels, made for online learning; catch: "relaxing" isn't the same as distracted), plus anything added to the brainstorm doc. Vote by hands; ties go to the one Detection can label most easily. After today everyone uses the same data.
- **First run together:** download one recording → `clean_eeg.py` makes `band_power_table.csv` → `focus_detector.py` with the table and `labels.csv` → read balanced accuracy and each class vs. chance. Goal: one real number on screen before leaving.
- **Milestones:** lit review completes Monday (Nov 30); prototype Dec 5 is next week; design freeze Dec 7 is up next.
- **Dec 5 deliverables (HARD deadline, pushed to GitHub by Sat Dec 5 before the meeting, no extensions):** Signal: `clean_eeg.py` on the shared dataset, a band power table for every recording, one before vs. after plot, windows dropped and why. Detection: focused/distracted labels, rules vs. LR vs. LDA in one table, balanced accuracy and each class vs. chance, which features did the work.
- **Dec 7 slide owners (picked at random, swaps allowed):** pipeline: Jerry, Audrey, Alp; Signal results: Miles, Haeun; ML results: Ian, Ibrahim; What we need from Hardware and Neuroscience: Rayyan, Abbey; Winter goals (live streaming Jan 29, demo Feb 8): Krish, Thanika. Fill in by Dec 5.
- **Next meeting:** Dec 5, online, rehearsal of the design freeze slides.
- **Decisions (as planned in the deck):** one shared dataset from today on; Dec 5 is a hard deadline; Dec 7 slide owners assigned; winter goal dates Jan 29 (live streaming) and Feb 8 (demo).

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
