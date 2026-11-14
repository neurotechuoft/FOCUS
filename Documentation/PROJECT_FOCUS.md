# Project FOCUS: Project Context

**FOCUS** = *Framework for Observing Concentration Using Signals*. NeurotechUofT R&D, 2026–2027.
A wearable that reads EEG in real time and gives a small wrist vibration when it detects signs that the user is losing focus during desk work.

> Compiled from the Software subsystem's weekly meeting slides and the 2026–27 subsystem member role postings, and refreshed every Saturday morning (Toronto time). The copy in the team repo (`Documentation/PROJECT_FOCUS.md`) is regenerated on every refresh, so edits made there are overwritten. Post corrections in the group chat instead.
> Sections 1–7 hold durable facts, section 8 is the current status, and section 9 has one entry per meeting.

**Last updated:** 2026-11-14 (Toronto)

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

**Software workstreams** (as of 2026-11-14; the lead wants roughly 4 Signal / 6 Detection):

| Workstream | Members | Scope |
|---|---|---|
| Signal Processing (2) | Alp, Krish | Clean messy EEG (blinks, jaw clenches), extract the patterns we care about. Fit: math, signals, NumPy |
| Detection & ML (8) | Thanika, Miles, Hauen, Abigayle, Jerry, Ian, Rayyan, Ibrahim | Decide focused vs distracted. Rules first, then ML. Fit: ML, stats, data |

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
| Misc./Workstreams \| Software Subsystem Project FOCUS | `1hlz5dTGmBeWbD1fUnT3uVuyl2yzDqFFjiz5RUPNrkQA` | Google Doc |
| Misc./Attendance \| Project FOCUS \| Software Subsytem | `1bI5dKps_hynZECaGdev0veCxtq3_db2rDScF3yD1Hfs` | Google Sheet |

The **Lit Review Table** mentioned in the slides is not in this folder as of 2026-11-14.

## 6. Team rules & conventions

- **Meetings:** Saturdays, **4:00 pm Toronto time, 1 hour**, starting at "T-Time". In person (downtown, room posted in the group chat) and online alternate. Calendar invites go to utoronto.ca emails.
- **Meeting format:** 5 min updates · 10 min learn something together · 30 min workstream progress · 10 min blockers · 5 min action items.
- **Can't attend?** Give a heads-up in the group chat. Stuck? Post in the chat **before Saturday**.
- **GitHub:** all code lives in `neurotechuoft/FOCUS`. From Week 2 on: work on your own branch, open a pull request, and someone reviews it before merging.
- **Never commit raw EEG data** (`.edf .bdf .set .fdt .vhdr .vmrk .eeg .fif`), plots (`week1_outputs/`, `outputs/`) or `.venv/`. Any data recorded from people later must stay private. A human pilot needs ethics approval.
- **Google Drive** holds task write-ups, paper summaries, meeting notes and docs. Code does not go there.
- **Group chat** is for questions, debugging, weekly updates, announcements and deadlines.
- **Expectations:** come to meetings or give a heads-up; hit agreed deadlines; ask early when stuck; write down what you did so others can build on it; document as we go, not just in April.
- **Handoff contract:** don't rename the band-power table columns (section 4).

## 7. Timeline & milestones

Tentative. It follows the project proposal. Latest status is from Meeting #2 (2026-11-14).

| Date | Milestone | Status (as of 2026-11-14) |
|---|---|---|
| Nov 7 | Kickoff, Software team onboarded | Done |
| Nov 15 | Initial concept review: leadership confirms custom EEG board + haptic wristband. Software input: Python on a laptop, rules first with ML alongside | This week |
| Nov 21 | Week 2 subteam tasks due; 2 paper summaries each in the Lit Review Table | Upcoming |
| Nov 30 | Lit review complete: biomarkers and attention task picked. Feeds **Paper 1** | On track |
| Dec 5 | Prototype + first detector: both pieces working on public data, a one-page pipeline design, and slides. Team rehearses Dec 5 | Started |
| Dec 3–7 | **System design freeze** (Dec 7): present progress, set winter goals | On track |
| Dec 9 on | Exams | n/a |
| Jan | Live streaming | Planned |
| Feb | First focus detector: simple rules + ML | Planned |
| Mar | V1 end to end: real-time detection + buzz. Midpoint review | Planned |
| Apr | Testing, refining, write-up. Pilot if ethics is approved | Planned |
| Oct 2026 / Feb 2027 | Twice-yearly general meetings | n/a |

**Meeting calendar** (Meeting #2 schedule, which replaces Meeting #1's):

| Date | Mode |
|---|---|
| Sat Nov 14 | Online |
| Sat Nov 21 | Online (changed from downtown) |
| Sat Nov 28 | **Downtown**, first in-person meeting |
| Sat Dec 5 | Online |
| After | Keeps alternating online / in person |

## 8. Current status & open action items

*Rewritten on every sync. Reflects the newest deck: Meeting #2, 2026-11-14.*

**Phase:** onboarding + research (November). Week 2 subteam work is underway, and the first prototype is due Dec 5.

**Open action items (due Sat Nov 21 unless noted):**
- [ ] Anyone switching to Signal Processing tells the Software Director (today or in the chat).
- [ ] Finish Week 1 starter tasks if not done: Google Doc in Drive → Tasks → Week 1 (dataset + source, sampling rate, channels, plots, paper summary).
- [ ] **Signal Processing:** pick the shared dataset with Detection; build `clean_eeg()` (bandpass, 60 Hz notch, blink and jaw-clench removal); 2 s windows moving every 0.5 s; output the band power table; try 2 artifact methods (threshold, ICA) and write down what works.
- [ ] **Detection & ML:** pick the shared dataset with Signal (it needs focused vs. distracted moments); derive labels from task errors and reaction times; split into pairs (labels, rules, ML); build a rules-based focus score, then logistic regression or LDA; report accuracy against chance. Don't wait for Signal: start on the starter script's rough band power and swap in the clean table when it's ready.
- [ ] **Everyone:** 2 paper summaries in the Lit Review Table by Nov 21. The first tab shows the format.
- [ ] Bring something that runs to the Nov 21 meeting (online).

**Open questions from the team (from the kickoff):** What should the first working demo look like? What comes first: live streaming, cleaning or detection? How should work split across workstreams? What will be the hardest part?

## 9. Meeting log

*One entry per meeting deck, newest first. Each entry is a summary, not a transcript. Open the source deck for full detail.*

### Meeting #2: 2026-11-14 (Sat), Online
Source: [2026/11/14 | Meeting #2](https://docs.google.com/presentation/d/1b-TDO6kwHgLwWZS_zocC2_kVz3Fv-4m6-uWqOE45TW8/edit) · led by Shrena Sribalan

- **Schedule change:** Nov 21 is now online. The first in-person meeting moves to **Sat Nov 28, downtown** (still 4:00 pm). Dec 5 is online, and meetings keep alternating after that.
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
