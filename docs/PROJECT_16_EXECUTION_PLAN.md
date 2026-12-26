# Project 16 — Execution Plan & Step-by-Step Architecture Guide

**Project:** AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation  
**Team:** Team of 4 — B. Ranga Charvik (`2520040108`), R. Gnaneshwar (`2520040076`), P. Kethan (`2520040033`), and H. Hemanth (`2520040036`)  
**Institution:** KLH University — Department of Electronics and Communication Engineering  
**Course:** Modern Communication Systems (`25EC2205E`)  
**Target Structure:** `adaptive-am-receiver/` (Clean, Modular, CPU-Friendly Group Submission Build)

---

## Overview

This document breaks down the **Master Prompt** step by step—explaining what each file does, the exact DSP/ML pipeline inside it, and how all modules connect together into a fast, reproducible, CPU-friendly simulation and Streamlit demo.

---

## Step-by-Step Breakdown

### Step 1: Project Scaffold & Environment (`requirements.txt`, `models/`, `outputs/`)
- **Goal:** Set up a clean, self-contained directory (`adaptive-am-receiver/`) with deterministic random seeds (`np.random.default_rng(42)`, `torch.manual_seed(42)`) so every run produces identical metrics, plots, and model weights.
- **What we do:**
  1. Create `requirements.txt` pinning CPU-friendly packages: `numpy`, `scipy`, `scikit-learn`, `torch`, `matplotlib`, `streamlit`, `joblib`, `pandas`.
  2. Create `models/` to persist trained artifacts (`noise_classifier.joblib`, `denoiser_1dcnn.pt`).
  3. Create `outputs/` to store generated Matplotlib PNGs, benchmark CSV tables, and the AI reasoning trace JSON.

---

### Step 2: Transmitter, Channel & Baseline Demodulator (`signal_sim.py`)
- **Goal:** Simulate the complete physical communication link without any external audio hardware.
- **What we do:**
  1. **Synthetic Baseband Generator:** Generate multi-tone mixtures and speech-like chirp/formant waveforms at audio rate ($f_a = 8\text{ kHz}$), then resample up to RF simulation rate ($f_s = 400\text{ kHz}$).
  2. **DSB-LC AM Modulator:** Compute $s(t) = A_c [1 + m \cdot m_n(t)] \cos(2\pi f_c t)$ with $f_c = 50\text{ kHz}$, $m = 0.7$, and peak normalization so there is no over-modulation clipping.
  3. **Calibrated Channel Noise Injector:** Add four controllable noise regimes calibrated to **in-band IF SNR** ($B_{\text{IF}} = 16\text{ kHz}$):
     - `clean`: No noise (reference baseline).
     - `awgn`: Broadband thermal Gaussian noise.
     - `tone`: Narrowband interfering sinusoid near the carrier ($f_c + \Delta f$).
     - `impulse`: Bernoulli-Gaussian high-amplitude ignition/spark spikes.
     - `mixed`: Combination of AWGN + tone + impulse.
  4. **Baseline Demodulator:** 4th-order Butterworth IF bandpass filter $\to$ Hilbert analytic envelope detector ($|s(t) + j\mathcal{H}\{s(t)\}|$) $\to$ DC blocking $\to$ anti-aliased decimation back to $8\text{ kHz}$.
  5. **In-Memory Audio Export:** Convert float audio arrays to 16-bit PCM WAV bytes (`io.BytesIO` + `wave`) for direct playback in Streamlit (`st.audio`).

---

### Step 3: Classical Adaptive Filters (`filters.py`)
- **Goal:** Provide fast, mathematically grounded time-domain cancellation for structured interference (narrowband tones and impulsive spikes).
- **What we do:**
  1. **NLMS Filter (Normalized Least Mean Squares):** $\mathcal{O}(M)$ per sample with input-power normalization ($\mu / (\|\mathbf{u}(n)\|^2 + \epsilon)$) so weight updates never blow up when signal amplitude changes.
  2. **RLS Filter (Recursive Least Squares):** $\mathcal{O}(M^2)$ Kalman-gain and inverse-correlation matrix ($\mathbf{P}(n)$) recursion with forgetting factor $\lambda \in (0, 1]$, converging in $<50$ iterations for low-SNR tone tracking.
  3. **Quadrature Tone Canceller:** Uses a 2-tap $[\cos(2\pi f_0 t), \sin(2\pi f_0 t)]$ reference at the detected offset frequency $f_0$ so it nulls the interferer without cancelling periodic message tones.
  4. **RF-Stage MAD Impulse Blanker:** Detects spikes via Median Absolute Deviation ($\text{Median} \pm \beta \cdot 1.4826 \cdot \text{MAD}$) *before* the IF filter so sparks do not ring across 40+ audio samples.

---

### Step 4: Lightweight PyTorch 1D-CNN Denoiser (`denoiser.py`)
- **Goal:** Suppress broadband/non-linear thermal AWGN where linear filters cannot separate speech/message harmonics from white noise.
- **What we do:**
  1. **Architecture:** Build a compact CPU-friendly 1D Convolutional Autoencoder (`Conv1d` encoder with dilations $1, 2, 4$ $\to$ latent bottleneck $\to$ decoder $\to$ `Tanh` output) with ~60k parameters.
  2. **Training Pipeline:** Synthesize clean/noisy baseband audio pairs across SNRs ($0\text{--}20\text{ dB}$), train with MSE / L1 + spectral loss on CPU in seconds, and save weights to `models/denoiser_1dcnn.pt`.
  3. **Inference Wrapper:** Load `models/denoiser_1dcnn.pt` cleanly in `eval()` mode (`torch.no_grad()`) for fast frame denoising.

---

### Step 5: Feature Extraction, ML Classifier & Smart Router (`router.py`)
- **Goal:** Make the receiver *cognitive* and *explainable*—diagnosing the channel impairment first and routing each frame to the best DSP/AI engine.
- **What we do:**
  1. **Physical DSP Feature Extractor:** Compute 5 discriminative features per RF frame:
     - **Kurtosis** ($\gamma_2$) — isolates impulsive spikes ($\gamma_2 \gg 3$).
     - **Crest Factor** (Peak / RMS) — captures transient excursions.
     - **Spectral Flatness (SFM)** — separates flat AWGN ($\approx 1$) from tonal peaks ($\approx 0$).
     - **Sideband Asymmetry & Narrowband Peak Ratio (NPR)** — uses DSB-LC Hermitian symmetry ($|X(f_c + \Delta f)|^2 - |X(f_c - \Delta f)|^2$) to pinpoint the exact jammer offset $f_0$ without confusing it with message sidebands.
     - **Non-Data-Aided SNR Estimate** ($M_2 M_4$ / spectral floor).
  2. **Random Forest Classifier (`scikit-learn`):** Train across all 5 classes (`clean`, `awgn`, `tone`, `impulse`, `mixed`) and persist to `models/noise_classifier.joblib`.
  3. **Smart Policy Router & Reasoning Trace:** Map `(predicted_class, confidence, features)` to the optimal action:
     - `clean` / high-SNR $\to$ **Optimal IF Bypass** (avoids adaptive misadjustment loss).
     - `tone` $\to$ **Quadrature Adaptive Notch** (RLS at low SNR, NLMS at high SNR).
     - `impulse` $\to$ **RF MAD Blanker** $\to$ Demodulator.
     - `awgn` (low SNR) $\to$ **1D-CNN Denoiser**.
     - `mixed` $\to$ **Hybrid Cascade** (RF Blanker $\to$ Demodulator $\to$ Adaptive Notch / 1D-CNN).
     - Save structured decisions + human-readable reasons to `outputs/reasoning_trace.json`.

---

### Step 6: Automated Benchmarking & Plots (`evaluate.py`)
- **Goal:** Prove quantitatively that the AI Router outperforms every fixed receiver across all noise types and SNRs.
- **What we do:**
  1. Sweep SNRs (`5, 10, 15, 20, 25 dB`) across `awgn`, `tone`, `impulse`, and `mixed`.
  2. Compare **Fixed Envelope Baseline**, **Fixed NLMS**, **Fixed 1D-CNN**, and **AI Smart Router** using **Scale-Invariant SNR (SI-SNR)**, **Correlation**, and **RMSE**.
  3. Export:
     - `outputs/benchmark_metrics.csv`
     - `outputs/snr_comparison.png` (SI-SNR vs. Input SNR curves)
     - `outputs/confusion_matrix.png` (Classifier accuracy & confusion matrix)
     - `outputs/waveform_spectrum_demo.png` (Time & FFT before/after comparison)

---

### Step 7: Interactive Streamlit Demo UI (`app.py`)
- **Goal:** Provide a live, professor-ready interactive dashboard to demonstrate the entire system in real time.
- **What we do:**
  1. **Sidebar Controls:** Scenario selector (`clean`, `awgn`, `tone`, `impulse`, `mixed`), SNR slider (`0–30 dB`), tone offset slider, impulse probability slider, and signal type (`multitone` / `speech-like`).
  2. **AI Diagnosis Panel:** Show predicted noise class, confidence bar chart, extracted DSP features, and the live **Reasoning Trace** explaining *why* that filter path was chosen.
  3. **Visualizations:** Side-by-side time-domain waveforms and FFT frequency spectra (Clean vs. Noisy vs. AI-Recovered).
  4. **Audio Playback (`st.audio`):** Three in-memory WAV players so you can listen to Clean, Corrupted, and AI-Cleaned audio directly in the browser.

---

### Step 8: Documentation (`README.md`)
- **Goal:** Provide clear setup, architecture overview, and one-command instructions for running evaluation and launching the demo.
- **What we do:** Document installation (`pip install -r requirements.txt`), model training/evaluation (`python evaluate.py`), and dashboard launch (`streamlit run app.py`) with expected benchmark tables and team credits (B. Ranga Charvik `2520040108`, R. Gnaneshwar `2520040076`, P. Kethan `2520040033`, H. Hemanth `2520040036` — KLH University, `25EC2205E`).
