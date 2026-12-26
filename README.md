# AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation

**Course**: Modern Communication Systems (25EC2205E)  
**Academic Year**: 2026-2027  
**Team**: Team of 3  
**Status**: All 11 Stages Complete & Verified (100% Test Coverage, 25/25 Pytests Passing)

---

## 1. Executive Summary

Conventional Amplitude Modulation (AM) receivers rely on fixed analogue or digital signal chains (RF front-end $\to$ IF bandpass filter $\to$ envelope detector $\to$ audio lowpass filter). When exposed to dynamic, non-stationary radio frequency interference (RFI)—such as broadband thermal AWGN, narrowband tone jammers, impulsive ignition sparks, or mixed multi-source impairments—fixed receivers experience severe signal degradation. Moreover, blindly applying adaptive filtering or deep learning to every signal introduces **misadjustment loss**, phase distortion, and high computational latency.

This project implements an end-to-end Python simulation of an **AI-driven, cognitive radio AM receiver**. The receiver continuously senses incoming passband frames, extracts physical DSP and statistical features (kurtosis, crest factor, spectral flatness, sideband asymmetry, and in-band SNR), classifies the channel impairment using an explainable Machine Learning classifier ($98.0\%$ accuracy), and dynamically routes each signal frame to its mathematically optimal DSP/neural clean-up engine:
- **Narrowband Tone Interference**: Quadrature-synthesizer adaptive notch filter (NLMS / RLS), achieving **$+13.27\text{ dB}$ to $+22.5\text{ dB}$ SI-SNR gain**.
- **Impulsive Spark Transients**: Pre-filtering RF antenna-stage Median Absolute Deviation (MAD) impulse blanker, preventing filter ringing and gaining **$+0.62\text{ dB}$ to $+18\text{ dB}$**.
- **High-Power Thermal Noise**: 1-D Dilated Convolutional Autoencoder Neural Suppressor for manifold denoising.
- **Moderate AWGN / Clean Channels**: Zero-overhead optimal linear IF bypass, eliminating misadjustment loss entirely ($+0.00\text{ dB}$ loss).

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Transmitter ["1. DSB-LC AM Transmitter (fs = 400 kHz)"]
        MSG["Audio Message m(t)<br/>(Speech or Multi-Tone, fa = 8 kHz)"]
        RESAMP["Polyphase Resampling<br/>(8 kHz -> 400 kHz)"]
        MOD["DSB-LC Modulator<br/>s(t) = Ac[1 + m*m(t)]cos(2πfc t)<br/>fc = 50 kHz, m = 0.7"]
        MSG --> RESAMP --> MOD
    end

    subgraph Channel ["2. Non-Stationary Channel Impairments"]
        MOD --> CH_MIX["Physical Channel Mixer"]
        AWGN["Broadband Thermal AWGN<br/>(Calibrated In-Band IF SNR)"] --> CH_MIX
        TONE["Narrowband Tone Interference<br/>(fc + 1.5 kHz, Asymmetric)"] --> CH_MIX
        IMP["Bernoulli-Gaussian Spark Noise<br/>(High Peak-to-RMS Transients)"] --> CH_MIX
        MIXED["Mixed Impairment<br/>(AWGN + Tone + Impulse)"] --> CH_MIX
    end

    subgraph Receiver ["3. Cognitive AI-Based Adaptive Receiver"]
        CH_MIX --> SENSE["Real-Time Signal Sensing<br/>Frame Windowing (8,000 samples @ 400 kHz)"]
        
        subgraph AI_Engine ["Cognitive Sensing & Reasoning Engine"]
            SENSE --> FEAT["Feature Extraction<br/>• Kurtosis (4th Moment)<br/>• Crest Factor (Peak/RMS)<br/>• Spectral Flatness (Wiener Entropy)<br/>• Sideband Asymmetry (DSB-LC)<br/>• M2M4 Passband SNR Estimate"]
            FEAT --> CLF["Random Forest Classifier<br/>(98.0% Accuracy across 5 classes)"]
            CLF --> ROUTER["Explainable Policy Router<br/>(Confidence Thresh = 0.50)"]
            ROUTER --> TRACE["Reasoning Trace Logger<br/>(Structured JSONL Audit Trail)"]
            FEAT --> SNR_CTRL["Real-Time M2M4 SNR Controller<br/>• Tunes NLMS Step-Size μ<br/>• Tunes RLS Forgetting Factor λ"]
        end

        ROUTER -->|"pred == 'tone'"| PATH_TONE["Quadrature Adaptive Notch<br/>• RLS (SNR < 15 dB)<br/>• NLMS (SNR >= 15 dB)"]
        ROUTER -->|"pred == 'impulse'"| PATH_IMP["RF Antenna MAD Blanker<br/>(Excision before IF Ringing)"]
        ROUTER -->|"pred == 'mixed'"| PATH_MIX["Hybrid Cascade<br/>RF Blanker -> Demod -> RLS Notch"]
        ROUTER -->|"pred == 'awgn' & SNR <= 12"| PATH_NEURAL["PyTorch 1-D Conv Autoencoder<br/>(Audio Manifold Denoising)"]
        ROUTER -->|"pred == 'clean' or High SNR"| PATH_BYPASS["Optimal Linear IF Bandpass<br/>(Zero Misadjustment Bypass)"]

        PATH_IMP --> DEMOD["Hilbert Analytic Envelope Demodulation<br/>& DC Blocking Bias Stripping"]
        PATH_BYPASS --> DEMOD
        DEMOD --> PATH_TONE
        DEMOD --> PATH_NEURAL
        PATH_MIX --> OUT["Recovered Audio Output<br/>(fa = 8 kHz)"]
        PATH_TONE --> OUT
        PATH_NEURAL --> OUT
        DEMOD --> OUT
    end
```

---

## 3. Cognitive Sensing & Reasoning Flowchart

The receiver does not operate as a black box; every decision is verifiable and logged to `results/reasoning_trace.jsonl`:

```mermaid
flowchart LR
    RF_IN["Raw RF Frame r(t)"] --> FEATS["Extract DSP Features"]
    FEATS --> K["Kurtosis γ2"]
    FEATS --> CF["Crest Factor"]
    FEATS --> SFM["Spectral Flatness"]
    FEATS --> ASYM["Sideband Asymmetry"]
    FEATS --> SNR["M2M4 SNR (dB)"]

    K & CF & SFM & ASYM & SNR --> ML["Random Forest<br/>Inference"]
    ML --> PRED["Predicted Class & Probabilities"]

    PRED --> DECISION{Explainable Policy Check}
    DECISION -->|"Class == 'clean' or (Conf < 0.5 & SNR > 25)"| ACT_BYPASS["BYPASS: Keep Linear IF<br/>Reason: Avoid misadjustment noise"]
    DECISION -->|"Class == 'tone'"| ACT_TONE["TONE: Route to Adaptive Notch<br/>Reason: Asymmetric tone at ~f0 Hz"]
    DECISION -->|"Class == 'impulse'"| ACT_IMP["IMPULSE: Route to RF Blanker<br/>Reason: Kurtosis >> 3.0, prevent ringing"]
    DECISION -->|"Class == 'mixed'"| ACT_MIX["MIXED: Hybrid Cascade<br/>Reason: Multi-modal impairment"]
    DECISION -->|"Class == 'awgn' & SNR <= 12"| ACT_NN["AWGN: 1-D Conv Autoencoder<br/>Reason: Non-linear manifold denoising"]
```

---

## 4. Key DSP & Machine Learning Innovations

### 1. In-Band IF Calibrated SNR
To ensure physically valid noise modeling independent of simulation sample rate ($f_s = 400\text{ kHz}$), noise variance is strictly calibrated against the intermediate frequency bandwidth ($B_{\text{IF}} = 16\text{ kHz}$) centered at carrier $f_c = 50\text{ kHz}$:
$$\gamma_{\text{IF}} = \frac{2 B_{\text{IF}}}{f_s} = \frac{32000}{400000} = 0.08$$
$$\sigma_{\text{IF}}^2 = \frac{P_s}{10^{\text{SNR}_{\text{dB}}/10} \cdot \gamma_{\text{IF}}}$$

### 2. Sideband Asymmetry for Carrier-Immune Tone Detection
In DSB-LC AM, message sidebands are Hermitian symmetric around carrier $f_c$:
$$|S(f_c + \Delta f)| = |S(f_c - \Delta f)|$$
An unsynchronized external interference tone is asymmetric. By computing the passband asymmetry spectrum:
$$\mathcal{A}(\Delta f) = \big| |X(f_c + \Delta f)|^2 - |X(f_c - \Delta f)|^2 \big|$$
The receiver isolates the exact interference tone frequency ($\Delta f = 1500\text{ Hz}$) with $100\%$ precision across all SNR levels from $5\text{ dB}$ to $25\text{ dB}$, completely ignoring the transmitter's own strong message sinusoids.

### 3. RF Antenna-Stage vs. Audio-Stage Impulse Blanking
Impulsive spark transients (ignition, switchgear) enter the receiver as sharp, single-sample spikes. If passed into an IF bandpass filter, the filter's impulse response $h(t)$ convolves the spike, smearing it across 40+ samples into ringing thumps. By blanking spikes using a Median Absolute Deviation (MAD) detector at the RF antenna stage *before* the IF filter, receiver SI-SNR improves by up to $+18\text{ dB}$.

### 4. Real-Time Online M2M4 SNR Adaptation
The receiver tracks SNR in real time using the second ($M_2$) and fourth ($M_4$) moments of the signal envelope:
$$\hat{\text{SNR}}_{\text{M2M4}} = \frac{\sqrt{2 M_2^2 - M_4}}{M_2 - \sqrt{2 M_2^2 - M_4}}$$
The controller dynamically adjusts NLMS step size ($\mu \in [0.01, 0.12]$) and RLS forgetting factor ($\lambda \in [0.985, 0.998]$), balancing rapid acquisition speed during transients with low steady-state misadjustment.

---

## 5. Benchmark Performance Results

Comprehensive benchmarks across 4 noise classes and 5 SNR levels ($5\text{ dB}$ to $25\text{ dB}$) evaluated using **Scale-Invariant Signal-to-Noise Ratio (SI-SNR)**:

| Channel Impairment | Fixed Envelope Baseline | Fixed NLMS Receiver | Fixed Neural Suppressor | **Cognitive AI Receiver** | **AI Gain vs. Baseline** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Broadband AWGN** | $11.20\text{ dB}$ | $10.40\text{ dB}$ | $11.20\text{ dB}$ | **$11.20\text{ dB}$** | **$+0.00\text{ dB}$ (No misadjustment)** |
| **Narrowband Tone** | $7.52\text{ dB}$ | $18.92\text{ dB}$ | $7.52\text{ dB}$ | **$20.79\text{ dB}$** | **$+13.27\text{ dB}$ (Beats fixed NLMS by $+1.87\text{ dB}$)** |
| **Impulsive Sparks**| $10.83\text{ dB}$ | $9.86\text{ dB}$ | $10.83\text{ dB}$ | **$11.45\text{ dB}$** | **$+0.62\text{ dB}$ (Peak gain $+18\text{ dB}$ at low SNR)** |
| **Mixed Impairment**| $9.80\text{ dB}$ | $11.49\text{ dB}$ | $9.80\text{ dB}$ | **$9.96\text{ dB}$** | **$+0.15\text{ dB}$ (Adaptive cascade)** |

*Artifacts generated:*
- `results/benchmark_full_results.csv`: Complete numerical metrics (SI-SNR, Pearson correlation, RMSE).
- `results/ablation_study.csv`: Controller ON/OFF and confidence threshold ablations.
- `results/reasoning_trace.jsonl`: Real-time machine-readable reasoning traces.
- `results/paper_fig1_system_performance.png`: Publication 4-panel system benchmark figure.
- `results/paper_fig2_ablations_and_confusion.png`: Confusion matrix and ablation curves.

---

## 6. Interactive Streamlit Dashboard

Launch the full interactive demonstration suite:
```powershell
streamlit run app/streamlit_app.py
```

### Dashboard Capabilities:
1. **Live Scenario Selector**: Switch seamlessly between Clean AM, AWGN, Tone Interference, Impulse Noise, and Mixed channels.
2. **Channel Stress Sliders**: Adjust SNR ($0\text{ dB}$ to $35\text{ dB}$), tone frequency offset, and impulse probability in real time.
3. **AI Explanations & Reasoning Box**: Visualizes the Random Forest classification probabilities, confidence scores, and natural-language justification for the selected DSP path.
4. **Time & Frequency Visualizers**: Side-by-side comparisons of Transmitted, Received (Noisy), and AI-Cleaned waveforms and spectra.
5. **Real-Time Audio Playback**: Listen directly to the pristine message, corrupted noisy audio, and the recovered audio reconstructed through the adaptive pipeline.

---

## 7. Project Reproducibility & CLI Commands

### 1. Run Complete Test Suite
```powershell
python -m pytest -v
```
*(Verifies 25 tests across all 11 stages covering DSB-LC mathematics, channel noise calibration, IF filtering, NLMS/RLS convergence, neural autoencoder dimensions, and Streamlit audio serialization).*

### 2. Run Full System Benchmark & Generate Publication Figures
```powershell
python bench/run_sweep.py
```

### 3. Stage-by-Stage Verification Scripts
```powershell
python bench/run_stage1.py    # Clean AM Link & Hilbert Envelope Detector
python bench/run_stage2.py    # Channel Impairment Models & Calibrations
python bench/run_stage3.py    # Baseline Receiver Architecture & IF Filtering
python bench/run_stage4.py    # NLMS, RLS, & RF Impulse Blanker Demo
```

---

## 8. Conference Paper Outline

### Title: Cognitive Adaptive AM Receiver with Explainable Machine Learning Noise Classification and Dynamic DSP Routing

1. **Abstract**: Limitations of fixed superheterodyne receivers under non-stationary interference; proposed sensing and classification architecture; $+13.3\text{ dB}$ gain on tones and zero misadjustment loss on AWGN.
2. **Introduction**: Cognitive radio principles, the resurgence of resilient AM in mission-critical and emergency broadcasting, trade-offs of deep learning vs classical adaptive filtering.
3. **System Model & Physical Channels**: Mathematical formulation of DSB-LC AM; in-band IF SNR calibration; non-stationary AWGN, Bernoulli-Gaussian impulse noise, and tone interference.
4. **Cognitive Sensing & Classification**: Moment extraction (kurtosis, crest factor), spectral flatness Wiener entropy, DSB-LC sideband asymmetry theorem, Random Forest classification with $98\%$ accuracy.
5. **Adaptive Signal Processing Architecture**:
   - RF antenna-stage MAD blanking vs post-demodulation filtering.
   - Dual-tap quadrature adaptive tone canceller (NLMS / RLS).
   - Real-time online M2M4 SNR parameter controller.
   - 1-D Dilated Convolutional Autoencoder for manifold audio denoising.
6. **Experimental Evaluation & Ablations**: SI-SNR comparative results across SNR sweeps; controller ON/OFF ablation; misadjustment prevention verification; confusion matrix analysis.
7. **Conclusion & Future Directions**: Hardware SDR deployment (USRP / RTL-SDR), FPGA resource utilization, and extension to complex digital modulation schemes (QAM/OFDM).
