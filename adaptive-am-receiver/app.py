"""Interactive Streamlit Demo UI for Project 16:
AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation.

KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
Team: B. Ranga Charvik (2520040108), R. Gnaneshwar (2520040076),
      P. Kethan (2520040033), H. Hemanth (2520040036)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from denoiser import load_denoiser
from router import SmartRouter, load_classifier
from signal_sim import (
    AUDIO_SAMPLE_RATE,
    CARRIER_FREQ,
    DEFAULT_SEED,
    IF_BANDWIDTH,
    RF_SAMPLE_RATE,
    audio_to_wav_bytes,
    compute_metrics,
    demodulate_am,
    generate_message,
    inject_noise,
    modulate_am,
    resample_to_rf,
)

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

st.set_page_config(
    page_title="Project 16: AI-Based Adaptive AM Receiver",
    page_icon="📡",
    layout="wide",
)

st.title("📡 AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation")
st.caption(
    "KLH University • Department of ECE • Modern Communication Systems (25EC2205E) | "
    "Team: B. Ranga Charvik (2520040108), R. Gnaneshwar (2520040076), P. Kethan (2520040033), H. Hemanth (2520040036)"
)


@st.cache_resource
def get_router() -> SmartRouter:
    clf = load_classifier()
    cnn = load_denoiser()
    return SmartRouter(classifier=clf, denoiser=cnn, confidence_threshold=0.50)


router = get_router()

# Sidebar Controls
st.sidebar.header("Channel & Signal Controls")
signal_type = st.sidebar.selectbox("Baseband Message Type", ["multitone", "speech_like"], index=0)
noise_type = st.sidebar.selectbox("Channel Noise Regime", ["tone", "awgn", "impulse", "mixed", "clean"], index=0)
snr_db = st.sidebar.slider("Input In-Band SNR (dB)", min_value=0.0, max_value=30.0, value=10.0, step=1.0)
tone_offset_hz = st.sidebar.slider("Interference Tone Offset (Hz)", min_value=400.0, max_value=3500.0, value=1500.0, step=100.0)
impulse_prob = st.sidebar.slider("Impulse Arrival Probability", min_value=0.001, max_value=0.020, value=0.005, step=0.001, format="%.3f")
duration_sec = st.sidebar.slider("Simulation Duration (s)", min_value=0.05, max_value=0.50, value=0.10, step=0.05)

# Run End-to-End Simulation
_, m_aud = generate_message(duration_sec, AUDIO_SAMPLE_RATE, signal_type, seed=DEFAULT_SEED)
t_rf, m_rf = resample_to_rf(m_aud, AUDIO_SAMPLE_RATE, RF_SAMPLE_RATE)
s_rf = modulate_am(t_rf, m_rf, CARRIER_FREQ)
_, clean_demod = demodulate_am(s_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)

r_rf, _ = inject_noise(
    s_rf, t_rf, noise_type=noise_type, snr_db=snr_db,
    tone_offset_hz=tone_offset_hz, impulse_prob=impulse_prob, seed=DEFAULT_SEED
)

result = router.process_frame(r_rf, frame_idx=0)
t_aud = result["t_audio"]
baseline_aud = result["baseline_audio"]
cleaned_aud = result["cleaned_audio"]
decision = result["decision"]

steady = int(0.01 * AUDIO_SAMPLE_RATE)
m_base = compute_metrics(clean_demod[steady:], baseline_aud[steady:])
m_ai = compute_metrics(clean_demod[steady:], cleaned_aud[steady:])
gain_db = m_ai["si_snr_db"] - m_base["si_snr_db"]

# Metrics Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Noise Class", decision["predicted_class"].upper(), f"Conf: {decision['confidence']:.1%}")
c2.metric("Selected DSP Path", decision["chosen_path"].upper())
c3.metric("Fixed Envelope SI-SNR", f"{m_base['si_snr_db']:.2f} dB")
c4.metric("AI Smart Router SI-SNR", f"{m_ai['si_snr_db']:.2f} dB", f"{gain_db:+.2f} dB")

# Explainable Reasoning Box
st.info(f"**AI Reasoning Trace:** {decision['reason']}")

# Audio Playback Station (In-Memory WAV)
st.subheader("🔊 Audio Comparison (In-Memory Synthetic WAV)")
a1, a2, a3 = st.columns(3)
with a1:
    st.markdown("**Clean Reference Audio**")
    st.audio(audio_to_wav_bytes(clean_demod, AUDIO_SAMPLE_RATE), format="audio/wav")
with a2:
    st.markdown("**Noisy Fixed Receiver**")
    st.audio(audio_to_wav_bytes(baseline_aud, AUDIO_SAMPLE_RATE), format="audio/wav")
with a3:
    st.markdown("**AI Router Output**")
    st.audio(audio_to_wav_bytes(cleaned_aud, AUDIO_SAMPLE_RATE), format="audio/wav")

# Tabs for Waveforms, Spectra, Diagnosis, and Benchmarks
tab1, tab2, tab3, tab4 = st.tabs(["Time Waveforms", "Frequency Spectra", "Classifier Features & Probs", "Saved Benchmark Plots"])

with tab1:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ms = t_aud * 1000.0
    show_n = min(len(ms), 400)
    ax.plot(ms[:show_n], baseline_aud[:show_n], color="#dc3545", alpha=0.5, label="Fixed Envelope (Noisy)")
    ax.plot(ms[:show_n], clean_demod[:show_n], color="#198754", linestyle="--", linewidth=1.5, label="Clean Reference")
    ax.plot(ms[:show_n], cleaned_aud[:show_n], color="#0d6efd", linewidth=1.4, label="AI Router Output")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Recovered Audio Waveform (First 50 ms)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    freqs = np.fft.rfftfreq(len(baseline_aud), d=1.0 / AUDIO_SAMPLE_RATE)
    win = np.hanning(len(baseline_aud))
    psd_base = 20 * np.log10(np.abs(np.fft.rfft(baseline_aud * win)) + 1e-9)
    psd_ai = 20 * np.log10(np.abs(np.fft.rfft(cleaned_aud * win)) + 1e-9)
    ax.plot(freqs, psd_base, color="#dc3545", alpha=0.6, label="Fixed Envelope Spectrum")
    ax.plot(freqs, psd_ai, color="#0d6efd", linewidth=1.5, label="AI Router Spectrum")
    ax.set_xlim(0, 4000)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Demodulated Audio Power Spectrum")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Class Probability Distribution**")
        prob_df = pd.DataFrame(
            list(decision["probabilities"].items()), columns=["Class", "Probability"]
        ).set_index("Class")
        st.bar_chart(prob_df)
    with col_r:
        st.markdown("**Extracted Physical DSP Features**")
        st.json(decision["features"])

with tab4:
    snr_img = OUTPUTS_DIR / "snr_comparison.png"
    cm_img = OUTPUTS_DIR / "confusion_matrix.png"
    if snr_img.exists() and cm_img.exists():
        b1, b2 = st.columns(2)
        b1.image(str(snr_img), caption="SI-SNR Sweep Across Noise Types")
        b2.image(str(cm_img), caption="Random Forest Confusion Matrix")
    else:
        st.warning("Run `python evaluate.py` first to generate benchmark plots in `outputs/`.")
