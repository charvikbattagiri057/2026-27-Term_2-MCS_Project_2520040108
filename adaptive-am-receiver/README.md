# MCS Project 16 — AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation

**Institution:** KLH University — Department of Electronics and Communication Engineering  
**Course:** Modern Communication Systems (`25EC2205E`)  
**Team Members:**
- **B. Ranga Charvik** (`2520040108`)
- **R. Gnaneshwar** (`2520040076`)
- **P. Kethan** (`2520040033`)
- **H. Hemanth** (`2520040036`)

---

## Overview
This project implements a modular, CPU-friendly **Cognitive AI-Based Adaptive AM Receiver**. Instead of applying a single fixed filter to all channels, the receiver senses incoming RF passband frames, extracts statistical and spectral DSP features (kurtosis, crest factor, spectral flatness, and DSB-LC sideband asymmetry), classifies the noise regime (`clean`, `awgn`, `tone`, `impulse`, `mixed`) using a **scikit-learn Random Forest**, and routes each frame to its optimal engine:

- **Narrowband Tone Interference:** 2-tap quadrature adaptive notch filter (**NLMS / RLS**) tuned by an online $M_2M_4$ SNR controller.
- **Impulsive Spark Noise:** Pre-filtering RF antenna-stage **MAD Impulse Blanker** (prevents IF filter ringing).
- **High-Power Broadband AWGN:** Lightweight **PyTorch 1D-CNN Autoencoder** (~63k parameters, CPU-fast).
- **Clean / Moderate-SNR Channels:** Optimal linear 4th-order Butterworth IF bypass (zero misadjustment loss).

---

## Folder Structure
```text
adaptive-am-receiver/
├── requirements.txt     # CPU-friendly dependencies
├── README.md            # Project overview & quickstart
├── signal_sim.py        # AM transmitter, channel noise injector, demodulator & WAV export
├── filters.py           # NLMS, RLS, quadrature notch, RF MAD blanker & M2M4 controller
├── denoiser.py          # Lightweight PyTorch 1D-CNN autoencoder trainer & inference
├── router.py            # DSP feature extractor, Random Forest classifier & smart router
├── evaluate.py          # Multi-SNR benchmark runner, plot & CSV/JSON exporter
├── app.py               # Interactive Streamlit demo UI
├── models/              # Saved PyTorch weights (.pt) & scikit-learn classifier (.joblib)
└── outputs/             # Generated Matplotlib PNGs, metrics CSV, and reasoning trace JSON
```

---

## Quickstart

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Train Models & Run Full Benchmark Suite
```powershell
python evaluate.py
```
This trains and saves `models/noise_classifier.joblib` and `models/denoiser_1dcnn.pt`, runs the `5–25 dB` SNR sweep across all noise types, and saves plots, CSV metrics, and `outputs/reasoning_trace.json`.

### 3. Launch Interactive Streamlit Dashboard
```powershell
streamlit run app.py
```
Use the sidebar sliders to test different noise types, SNR levels, and interference offsets, inspect live AI reasoning traces, and listen to Clean vs. Noisy vs. AI-Cleaned audio directly in your browser.
