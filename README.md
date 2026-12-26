# SignBridge AI — Real-Time Indian Sign Language to Speech Translator

SignBridge AI is a real-time **Indian Sign Language (ISL) to Speech** assistive web application built directly on top of the existing **GestureTalk** project and trained LSTM model.

It connects your **local webcam → MediaPipe hand landmark tracking → TensorFlow/Keras LSTM gesture recognition → stabilized sentence construction → multilingual translation → actual spoken voice output** in **English**, **Telugu (`తెలుగు`)**, and **Hindi (`हिन्दी`)** (plus 18 additional languages).

> **Assistive Tool Disclaimer:** SignBridge AI is designed as an assistive communication tool and educational/research project. It is **not** a replacement for a qualified human Indian Sign Language interpreter.

---

## Features

- **Real-Time Local Webcam & Hand Tracking**
  - Thread-safe background capture pipeline with Windows DirectShow (`CAP_DSHOW`) support.
  - Color-coded Left (`L` teal) / Right (`R` amber) MediaPipe hand skeleton overlays.
  - Live FPS, mirror toggle, landmark overlay toggle, and graceful camera error handling.
- **Preserved GestureTalk AI Model (`v1.0-legacy`)**
  - Keeps and loads the existing `isl_lstm_model.keras` (`input=(None, 20, 126)`, `output=(None, 28)`) with **no retraining required**.
  - Correctly maps predictions using `labels.npy` (alphabetical, matching `train_lstm_model.py`).
  - Uses probability averaging, majority voting, adjustable confidence threshold, and transition-gated duplicate suppression.
- **Reliable Sentence Construction**
  - Separates the *currently detected sign* from the *accumulated sentence*.
  - Prevents repeated additions while holding the same gesture.
  - Supports **Auto-Add (hands-free)** and **Manual Confirm / Skip** modes.
  - Includes per-word removal, Undo Last, Clear Sentence, inline Edit Sentence, and custom word/name input.
- **Voice Output — English, Telugu & Hindi Priority**
  - Primary quick-select pills for **English**, **Telugu**, and **Hindi** + 21-language selector.
  - **Multi-provider translation:** English passthrough (offline), `MyMemoryTranslator` (primary online, no API key), `GoogleTranslator` (backup), and a labeled offline 27-sign glossary fallback for Telugu/Hindi when offline.
  - **In-memory `gTTS` MP3 streaming** (zero leaked temp files).
  - **Controls:** Speak, Repeat, Stop, optional Auto-Speak after a 2.5s pause, and Speech Speed (`0.75×`–`1.5×`).
  - **Honest Offline Fallback:** Automatically detects installed Windows SAPI voices. On machines where only English desktop voices are installed, English falls back seamlessly to browser `speechSynthesis`, while Telugu/Hindi require internet via `gTTS` unless Windows language speech packs are installed.
- **Expandable ISL Studio (`/studio`)**
  - Record new 20-frame landmark sequences (numeric arrays only — no raw video saved).
  - Manage gesture labels and validate sequence shapes, NaN/Inf values, and class balance.
  - Train new versioned candidate models under `models/` (pure NumPy stratified split + metrics; never overwrites `isl_lstm_model.keras`) and activate them via `models/registry.json`.
- **High-Contrast Dark Accessible UI**
  - Responsive layout, large accessible buttons, ARIA labels, keyboard shortcuts (`Alt+S` Speak, `Alt+R` Repeat, `Alt+X` Stop, `Alt+Z` Undo), and live system status tiles.

---

## Architecture

```text
Webcam (local PC only)
  → MediaPipe Hands (21 landmarks × 2 hands = 126 features/frame)
  → Sequence Buffer (20 frames) + LSTM Inference (isl_lstm_model.keras)
  → Stabilization (probability average + majority vote + confidence gate)
  → SentenceBuilder (hold counter + transition reset + duplicate suppression)
  → TranslationService (English passthrough | MyMemory | Google | offline glossary)
  → SpeechService (in-memory gTTS MP3 | browser Web Speech API offline fallback for English)
  → Browser Audio Playback (Speak / Repeat / Stop / Speed / Auto-Speak)
```

---

## Folder Structure

```text
GestureTalk-main/
├── app.py                        # Flask entry point and REST/MJPEG API routes
├── config.py                     # Central config, languages, thresholds, offline glossary
├── requirements.txt              # Verified runtime dependencies
├── requirements-train.txt        # Optional extras for original standalone plotting scripts
├── isl_lstm_model.keras          # Original trained GestureTalk LSTM model (preserved)
├── labels.npy                    # Correct alphabetical label mapping (28 classes)
├── labels.csv                    # Original file (preserved; ordering differs from labels.npy)
├── signbridge/
│   ├── camera.py                 # Thread-safe webcam manager (CAP_DSHOW on Windows)
│   ├── landmarks.py              # MediaPipe tracker + legacy_v1 & per_hand_v2 extractors
│   ├── recognizer.py             # ModelRegistry + GestureRecognizer + stabilization
│   ├── sentence_builder.py       # Hold gating, duplicate suppression, edit/undo/clear
│   ├── translator.py             # Cached multi-provider translation + offline fallback
│   ├── speech.py                 # In-memory gTTS synthesis + Windows SAPI voice check
│   ├── dataset_manager.py        # Sequence storage, label CRUD, dataset validation
│   ├── trainer.py                # Background LSTM training & model versioning
│   └── pipeline.py               # Orchestrator worker thread (never blocked by TTS)
├── templates/
│   ├── landing.html              # Landing page (/)
│   ├── index.html                # Main Translator dashboard (/app)
│   └── studio.html               # Expandable ISL Studio (/studio)
├── static/
│   ├── css/app.css               # Accessible dark theme stylesheet
│   ├── js/app.js                 # Translator frontend controller
│   ├── js/studio.js              # Studio frontend controller
│   ├── logo.png                  # App logo (preserved)
│   └── hands-circle.png          # Original asset (preserved)
├── models/
│   └── registry.json             # Model version registry (defaults to v1.0-legacy)
├── tests/
│   └── test_signbridge.py        # Automated unit & API tests (no webcam needed)
└── logs/
    └── signbridge.log            # Rotating application log
```

> Original scripts (`collect_sequences.py`, `train_lstm_model.py`, `check_accuracy.py`, `dataset_analysis.py`, `fix_dataset_structure.py`, `generate_results_figures.py`), charts, screenshots, and `GestureTalk_Project_Documentation.pdf` are all preserved.

---

## Technology Stack

| Layer | Technology (Verified Versions) |
|---|---|
| Python | 3.10.11 (existing `.venv`) |
| Computer Vision | OpenCV 4.9.0.80, MediaPipe 0.10.18 |
| Deep Learning | TensorFlow 2.16.2, Keras 3.12.4, NumPy 1.26.4 |
| Web Backend | Flask 3.0.3, Flask-CORS 4.0.1 |
| Translation | `deep-translator` 1.11.4 (MyMemory + Google) |
| Speech (TTS) | `gTTS` 2.5.1 + Browser Web Speech API (English offline fallback) |
| Frontend | HTML5, CSS3 (Dark Accessible UI), Vanilla JS |

---

## Windows 11 Setup & Running (PowerShell)

Use your **existing Python 3.10.11 virtual environment** (`.venv`). Do **not** upgrade to Python 3.12/3.13 or install conflicting TensorFlow/NumPy/MediaPipe versions.

### 1. Open PowerShell in the project folder

```powershell
Set-Location "C:\Users\sunku\OneDrive\Desktop\GestureTalk-main"
```

### 2. Verify Python & packages (already installed in `.venv`)

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip list
```

*(Only if setting up on a brand-new Python 3.10 venv:)*

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Start SignBridge AI

```powershell
Set-Location "C:\Users\sunku\OneDrive\Desktop\GestureTalk-main"
.\.venv\Scripts\python.exe app.py
```

### 4. Open in your browser

- Main Translator: **http://127.0.0.1:5000/app**
- Landing Page: **http://127.0.0.1:5000/**
- ISL Studio: **http://127.0.0.1:5000/studio**

Press `Ctrl + C` in PowerShell to stop the server cleanly.

---

## PyCharm Interpreter Configuration

1. Open `C:\Users\sunku\OneDrive\Desktop\GestureTalk-main` in PyCharm.
2. Go to **File → Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter**.
3. Choose **Existing** and select:
   ```text
   C:\Users\sunku\OneDrive\Desktop\GestureTalk-main\.venv\Scripts\python.exe
   ```
4. Apply and run `app.py` (Run → Run 'app').

---

## How to Use

### Testing the Webcam
1. Open **http://127.0.0.1:5000/app**.
2. Click **Start Camera** and allow Windows camera permissions if prompted.
3. Raise a hand in front of the camera — verify the **Hand Tracking** status tile turns green (`Left hand`, `Right hand`, or `Both hands`) and colored skeletons appear.
4. Perform one of the 27 supported signs and hold it briefly until the hold meter reaches 100%.

### Using Speech Output
1. Build a sentence using signs (or type a word/name into the **Sentence Builder** box).
2. Click **English**, **Telugu**, or **Hindi** (or pick another language from **More languages**).
3. Click **Speak** (or press `Alt+S`).
4. Use **Repeat** (`Alt+R`) to replay without re-translating, **Stop** (`Alt+X`) to halt playback immediately, and **Speech Speed** to slow down or speed up.
5. Toggle **Auto-Speak after 2.5s pause** for hands-free speech once you pause with no hands visible.

### Collecting New Training Data & Expanding Vocabulary
1. Navigate to **ISL Studio** (`http://127.0.0.1:5000/studio`).
2. Create a new sign label (e.g. `DOCTOR`, `HOSPITAL`, `GOOD_MORNING`).
3. Start the camera and click **Record Sequence** (2-second countdown, then 20 landmark frames saved to `dataset/<LABEL>/`).
4. Collect at least **30 sequences per sign** (and include a `NO_SIGN` class) under varied hand positions and lighting.
5. Click **Validate Dataset**, then **Start Training** to train and evaluate a new version under `models/`.
6. Click **Activate** next to your newly trained model in the **Model Version Registry**.

> **Note on Public ISL Datasets:** For larger vocabulary expansion beyond webcam self-collection, consider public research datasets such as **INCLUDE** (isolated ISL word signs), **ISL-CSLTR** (continuous sentence-level ISL), and **CISLR** (large-vocabulary ISL corpus). Avoid confusing **WLASL** (American Sign Language) with ISL except as optional pre-training.

---

## Automated Tests

Run the unit & Flask integration test suite (works with no webcam attached):

```powershell
Set-Location "C:\Users\sunku\OneDrive\Desktop\GestureTalk-main"
.\.venv\Scripts\python.exe tests\test_signbridge.py
```

---

## Supported Vocabulary (Legacy Model: 27 ISL Signs + `NO_SIGN`)

`BATHROOM` · `DONT` · `FOOD` · `HELLO` · `HELP` · `I` · `INDIAN` · `I_LOVE_YOU` · `MY` · `NAME_IS` · `NICE` · `NO` · `OKAY` · `PLEASE` · `SORRY` · `THANK_YOU` · `THIS_PLACE` · `TIME` · `TO_MEET` · `UNDERSTAND` · `WANT` · `WATER` · `WELCOME` · `WHAT` · `WHERE` · `YES` · `YOU`

*(Plus `NO_SIGN` idle class at index 12 in `labels.npy`.)*

---

## Privacy & Known Limitations

- **Webcam privacy:** Video frames are processed 100% locally in memory and are never uploaded or saved.
- **Online text processing:** When translating into Telugu, Hindi, or other non-English languages, or generating `gTTS` audio, only the text sentence is sent to the translation/TTS provider over the internet.
- **Offline voice limitation:** Windows offline SAPI voices installed on typical systems (including this machine) are English-only (`Microsoft David`, `Hazel`, `Zira`). Telugu and Hindi speech require an internet connection via `gTTS` unless compatible Windows speech packs are installed.
- **Vocabulary scope:** The included pre-trained model only recognizes the **27 ISL signs** listed above (plus `NO_SIGN`). It cannot interpret arbitrary continuous ISL grammar until expanded with more training data.
- **Legacy normalization note:** The existing `isl_lstm_model.keras` uses GestureTalk's original `legacy_v1` normalization (`base = points[0]`). SignBridge AI preserves this exact math for `v1.0-legacy` so existing predictions stay valid, and offers `per_hand_v2` normalization when training new model versions in ISL Studio.
- **Label file mismatch:** `labels.csv` in the original repo is ordered differently from `labels.npy`. SignBridge AI deliberately reads `labels.npy` (alphabetical) to match `train_lstm_model.py`.
