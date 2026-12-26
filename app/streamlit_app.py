"""AMRx Interactive Streamlit Dashboard: Intelligent Noise Cancellation Demo.

Interactive radio receiver simulator with:
- Real-time scenario picker & SNR slider
- Live AI noise classifier & explainable "Why this path?" reasoning trace
- Waveform and spectrum visualizers
- In-browser and sounddevice audio playback
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Add src to pythonpath
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "src"))
sys.path.insert(0, str(repo_root))

from amrx import load_config
from amrx.adaptive import run_adaptive_notch_canceller, impulse_blanker
from amrx.channel import simulate_channel
from amrx.metrics import compute_audio_metrics
from amrx.neural import Conv1DNoiseSuppressor, suppress_audio_neural
from amrx.noise_id import NoiseClassifier
from amrx.router import RouterPolicy
from amrx.rx import demodulate_am_envelope
from amrx.signals import generate_message
from amrx.snr_opt import AdaptiveSNRController, estimate_snr_m2m4
from amrx.tx import modulate_am
from app.audio_io import save_audio_to_bytes, play_audio_sounddevice


st.set_page_config(
    page_title="AMRx: AI-Based Adaptive AM Receiver",
    page_icon="📻",
    layout="wide",
)


@st.cache_resource
def load_system_components():
    """Cache models and classifiers across browser refreshes."""
    classifier = NoiseClassifier(n_estimators=40, random_state=42)
    classifier.train_on_simulation_data(num_samples_per_class=60)
    neural_model = Conv1DNoiseSuppressor(in_channels=1, hidden_dim=20)
    neural_weights = Path("results/neural_suppressor.pt")
    if neural_weights.exists():
        import torch
        neural_model.load_state_dict(torch.load(neural_weights, weights_only=True))
    neural_model.eval()
    return classifier, neural_model


def main():
    st.title("📻 AMRx: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation")
    st.markdown(
        "*Modern Communication Systems (25EC2205E) — An explainable self-routing receiver that "
        "identifies channel impairments and dynamically routes signals to LMS, RLS, or Neural cancellation.*"
    )

    classifier, neural_model = load_system_components()
    router = RouterPolicy(confidence_threshold=0.50)
    snr_ctrl = AdaptiveSNRController()

    # Sidebar Controls
    st.sidebar.header("🎛️ Channel & Transmitter Controls")
    scenario = st.sidebar.selectbox(
        "Channel Impairment Scenario",
        ["tone", "impulse", "awgn", "mixed", "clean"],
        format_func=lambda x: {
            "tone": "Narrowband Tone (Whistle)",
            "impulse": "Impulse Noise (Sparks/Lightning)",
            "awgn": "AWGN (Thermal Hiss)",
            "mixed": "Mixed Impairments",
            "clean": "Pristine Channel (Clean)",
        }[x],
    )

    snr_knob = st.sidebar.slider(
        "Channel In-Band SNR (dB)",
        min_value=0.0,
        max_value=30.0,
        value=10.0,
        step=1.0,
        help="Controls the in-band signal-to-noise ratio over the 16 kHz IF receiver passband.",
    )

    msg_type = st.sidebar.selectbox("Message Type", ["speech", "multitone"])
    routing_mode = st.sidebar.selectbox(
        "Receiver Routing Mode",
        ["Automatic (AI Router)", "Force NLMS", "Force RLS", "Force RF Impulse Blanker", "Force Neural", "Bypass"],
    )
    snr_controller_enabled = st.sidebar.toggle("Enable Real-Time SNR Controller", value=True)

    # Simulation constants
    fs = 400000.0
    fs_audio = 8000.0
    fc = 50000.0
    duration = 0.08
    if_bw = 16000.0

    # 1. Transmitter
    t_rf, m_rf = generate_message(duration, fs, msg_type, seed=42)
    t_aud, m_aud = generate_message(duration, fs_audio, msg_type, seed=42)
    s_am, env_true, p_stats = modulate_am(t_rf, m_rf, fc, modulation_index=0.7)

    # Clean reference audio through receiver
    _, m_aud_clean = demodulate_am_envelope(
        s_am, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
    )

    # 2. Channel Simulation
    r_rf, noise, ch_stats = simulate_channel(
        s_rf=s_am,
        t=t_rf,
        noise_type=scenario,
        snr_db=snr_knob,
        sample_rate_hz=fs,
        carrier_freq_hz=fc,
        if_bandwidth_hz=if_bw,
        seed=42,
        tone_offset_hz=1500.0,
        prob_impulse=0.005,
    )

    # Baseline Demodulation (Conventional Receiver)
    _, m_raw_env = demodulate_am_envelope(
        r_rf, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
    )

    # 3. AI SENSING & ROUTING
    pred = classifier.predict(r_rf, fs, fc, if_bw)
    online_snr = estimate_snr_m2m4(m_raw_env)
    ctrl_params = snr_ctrl.compute_parameters(online_snr, enabled=snr_controller_enabled)
    trace = router.decide(pred, frame_idx=0, timestamp_sec=0.0)

    # Override path if manual mode chosen
    if routing_mode == "Force NLMS":
        chosen_path = "nlms_canceller"
    elif routing_mode == "Force RLS":
        chosen_path = "rls_canceller"
    elif routing_mode == "Force RF Impulse Blanker":
        chosen_path = "rf_impulse_blanker"
    elif routing_mode == "Force Neural":
        chosen_path = "neural_suppressor"
    elif routing_mode == "Bypass":
        chosen_path = "bypass"
    else:
        chosen_path = trace["chosen_path"]

    # 4. Execute Selected Processor
    min_l = min(len(m_aud_clean), len(m_raw_env))
    t_aud_eval = t_aud[:min_l]

    if chosen_path == "rf_impulse_blanker":
        r_proc, _, _ = impulse_blanker(r_rf, threshold_sigma=3.0, margin_samples=5)
        _, m_cleaned = demodulate_am_envelope(
            r_proc, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
        )
    elif chosen_path in ["rls_canceller", "nlms_canceller"]:
        m_name = "rls" if chosen_path == "rls_canceller" else "nlms"
        tone_f = trace["parameters"].get("tone_freq_hz", 1500.0)
        if tone_f > 10000:
            tone_f = abs(tone_f - fc)
        tone_f = max(300.0, min(3800.0, tone_f))
        m_cleaned, _, _ = run_adaptive_notch_canceller(
            m_raw_env[:min_l], t_aud_eval, tone_freq_hz=tone_f, method=m_name,
            step_size=ctrl_params["nlms_step_size"],
            forgetting_factor=ctrl_params["rls_forgetting_factor"],
        )
    elif chosen_path == "neural_suppressor":
        m_cleaned = suppress_audio_neural(m_raw_env[:min_l], model=neural_model)
    elif chosen_path == "hybrid_cascade":
        r_proc, _, _ = impulse_blanker(r_rf, threshold_sigma=3.0, margin_samples=5)
        _, m_demod_h = demodulate_am_envelope(
            r_proc, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
        )
        m_cleaned = suppress_audio_neural(m_demod_h[:min_l], model=neural_model)
    else:
        m_cleaned = m_raw_env[:min_l]

    # Metrics
    trim = max(4, int(0.05 * min_l))
    ref = m_aud_clean[trim:-trim]
    met_raw = compute_audio_metrics(ref, m_raw_env[:min_l][trim:-trim])
    met_clean = compute_audio_metrics(ref, m_cleaned[:min_l][trim:-trim])
    gain_db = met_clean["si_snr_db"] - met_raw["si_snr_db"]

    # Dashboard Metrics Banner
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Channel In-Band SNR", f"{snr_knob:.1f} dB")
    c2.metric("Raw Demod SI-SNR", f"{met_raw['si_snr_db']:.2f} dB")
    c3.metric("AI-Cleaned SI-SNR", f"{met_clean['si_snr_db']:.2f} dB", delta=f"{gain_db:+.2f} dB")
    c4.metric("Pearson Correlation ρ", f"{met_clean['correlation']:.4f}")

    # "Why this path?" Explainable Reasoning Trace Card
    st.subheader("🧠 Explainable Reasoning Trace (AI Decision Brain)")
    trace_box = st.container(border=True)
    with trace_box:
        tc1, tc2, tc3 = st.columns([1, 1, 2])
        tc1.markdown(f"**Detected Class**: `{trace['predicted_class'].upper()}`")
        tc1.markdown(f"**Confidence**: `{trace['confidence']:.1%}`")
        tc2.markdown(f"**Chosen Routing Path**: `{chosen_path}`")
        tc2.markdown(f"**Estimated SNR (M2M4)**: `{online_snr:.1f} dB`")
        tc3.markdown(f"**Reasoning Justification**:\n> *\"{trace['reason']}\"*")

        st.caption(
            f"**Extracted DSP Features**: Kurtosis: `{trace['features']['kurtosis']:.2f}` | "
            f"Crest Factor: `{trace['features']['crest_factor']:.2f}` | "
            f"Spectral Flatness: `{trace['features']['spectral_flatness']:.3f}` | "
            f"Narrowband Peak Ratio: `{trace['features']['narrowband_peak_ratio']:.2f}`"
        )

    # Waveform Visualizer Tabs
    tab_wave, tab_spec, tab_audio = st.tabs(["📈 Time-Domain Waveforms", "📊 Frequency Spectra", "🔊 Audio Playback"])

    with tab_wave:
        fig_w, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        t_ms = t_aud_eval * 1000
        show_idx = t_ms <= 25.0

        ax1.plot(t_ms[show_idx], m_raw_env[:min_l][show_idx], "r-", label="Raw Demodulated Audio", alpha=0.7)
        ax1.plot(t_ms[show_idx], ref[:len(t_ms)][show_idx], "k--", label="Ground Truth Reference", alpha=0.8)
        ax1.set_title("Unfiltered Conventional Receiver Output", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Amplitude")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(loc="upper right", fontsize=8)

        ax2.plot(t_ms[show_idx], m_cleaned[:min_l][show_idx], "g-", label=f"AI-Cleaned Audio ({chosen_path})", linewidth=1.5)
        ax2.plot(t_ms[show_idx], ref[:len(t_ms)][show_idx], "k--", label="Ground Truth Reference", alpha=0.8)
        ax2.set_title(f"AI-Routed Output (SI-SNR: {met_clean['si_snr_db']:.1f} dB, Gain: {gain_db:+.1f} dB)", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Time (ms)")
        ax2.set_ylabel("Amplitude")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig_w)
        plt.close(fig_w)

    with tab_spec:
        fig_s, ax_s = plt.subplots(figsize=(12, 3.8))
        fft_raw = np.abs(np.fft.rfft(m_raw_env[:min_l]))
        fft_clean = np.abs(np.fft.rfft(m_cleaned[:min_l]))
        freqs_a = np.fft.rfftfreq(min_l, d=1.0 / fs_audio)

        ax_s.plot(freqs_a, 20 * np.log10(np.maximum(fft_raw, 1e-6)), "r:", label="Raw Audio Spectrum", alpha=0.7)
        ax_s.plot(freqs_a, 20 * np.log10(np.maximum(fft_clean, 1e-6)), "g-", label="Cleaned Audio Spectrum", linewidth=1.5)
        ax_s.set_title("Baseband Audio Spectrum Comparison", fontsize=10, fontweight="bold")
        ax_s.set_xlabel("Frequency (Hz)")
        ax_s.set_ylabel("Magnitude (dB)")
        ax_s.grid(True, linestyle="--", alpha=0.4)
        ax_s.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

    with tab_audio:
        st.markdown("### 🎧 Listen to the Audio (In-Browser Playback)")
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("#### ❌ Noisy Unfiltered Audio")
            wav_noisy = save_audio_to_bytes(m_raw_env[:min_l], sample_rate_hz=int(fs_audio))
            st.audio(wav_noisy, format="audio/wav")

        with ac2:
            st.markdown("#### ✅ AI-Cleaned Audio")
            wav_clean = save_audio_to_bytes(m_cleaned[:min_l], sample_rate_hz=int(fs_audio))
            st.audio(wav_clean, format="audio/wav")

        st.caption("Audio is generated at standard 8 kHz voice sampling rate.")


if __name__ == "__main__":
    main()
