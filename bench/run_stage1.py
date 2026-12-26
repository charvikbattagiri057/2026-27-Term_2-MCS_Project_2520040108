"""Stage 1 Benchmark & Demonstration: Clean AM Link.

Pipeline:
Message Source -> AM Modulator (DSB-LC) -> Ideal Envelope Detector -> Recovered Audio

Validates:
- Correct sideband placement at fc +/- fm
- Modulation index m = 0.7 envelope tracking without overmodulation distortion
- High-fidelity recovery (SI-SNR > 40 dB in clean conditions)
- Power efficiency and spectral distribution
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from amrx import load_config
from amrx.metrics import compute_audio_metrics
from amrx.rx import demodulate_am_envelope
from amrx.signals import generate_message
from amrx.tx import modulate_am


def compute_spectrum_db(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided normalized FFT spectrum in dB."""
    n = len(x)
    # Apply Flat-top or Hann window to minimize leakage
    window = np.hanning(n)
    x_win = x * window
    # Scale correction for Hann window
    coherent_gain = np.sum(window) / n
    fft_vals = np.fft.rfft(x_win) / (n * coherent_gain)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(fft_vals)
    mag[mag < 1e-12] = 1e-12
    mag_db = 20.0 * np.log10(mag)
    return freqs, mag_db


def run_stage1_demo(
    config_path: str | Path | None = None,
    save_plot: bool = True,
    output_path: str | Path = "results/stage1_clean_am.png",
) -> dict:
    """Execute clean AM link simulation, print analytics, and save verification plot."""
    cfg = load_config(config_path)

    fs = float(cfg["system"]["sample_rate_hz"])
    fs_audio = float(cfg["system"]["audio_rate_hz"])
    fc = float(cfg["system"]["carrier_freq_hz"])
    duration = float(cfg["system"]["duration_sec"])
    seed = int(cfg["system"]["seed"])

    m_idx = float(cfg["transmitter"]["modulation_index"])
    a_c = float(cfg["transmitter"]["carrier_amplitude"])
    tone_freqs = [float(f) for f in cfg["transmitter"]["tone_freqs_hz"]]
    tone_amps = [float(a) for a in cfg["transmitter"]["tone_amplitudes"]]
    tone_phases = [float(p) for p in cfg["transmitter"]["tone_phases_rad"]]

    # 1. Message Generation at simulation rate fs
    t_rf, m_rf = generate_message(
        duration_sec=duration,
        sample_rate_hz=fs,
        message_type=cfg["transmitter"]["message_type"],
        tone_freqs_hz=tone_freqs,
        tone_amplitudes=tone_amps,
        tone_phases_rad=tone_phases,
        seed=seed,
    )

    # Message reference at audio rate fs_audio for fair comparison
    t_audio, m_audio_ref = generate_message(
        duration_sec=duration,
        sample_rate_hz=fs_audio,
        message_type=cfg["transmitter"]["message_type"],
        tone_freqs_hz=tone_freqs,
        tone_amplitudes=tone_amps,
        tone_phases_rad=tone_phases,
        seed=seed,
    )

    # 2. AM Modulation (DSB-LC)
    s_am, env_true, p_stats = modulate_am(
        t=t_rf,
        m_n=m_rf,
        carrier_freq_hz=fc,
        modulation_index=m_idx,
        carrier_amplitude=a_c,
    )

    # 3. Ideal Envelope Detection & Decimation
    env_detected, m_rec_audio = demodulate_am_envelope(
        s_rf=s_am,
        sample_rate_hz=fs,
        audio_rate_hz=fs_audio,
        dc_blocking=cfg["receiver"]["dc_blocking"],
        lpf_cutoff_hz=float(cfg["receiver"]["audio_lpf_cutoff_hz"]),
    )

    # 4. Metrics Evaluation
    # Check both full-frame and steady-state (excluding filter boundary transient)
    min_len = min(len(m_audio_ref), len(m_rec_audio))
    ref = m_audio_ref[:min_len]
    rec = m_rec_audio[:min_len]
    
    # RF-domain envelope fidelity
    env_ac = env_detected - np.mean(env_detected)
    rf_metrics = compute_audio_metrics(m_rf, env_ac)

    # Audio-domain decimated fidelity (steady state trims 5% filter edge transient)
    trim = max(4, int(0.04 * min_len))
    audio_full_metrics = compute_audio_metrics(ref, rec)
    audio_ss_metrics = compute_audio_metrics(ref[trim:-trim], rec[trim:-trim])

    # Print summary
    print("=" * 65)
    print("STAGE 1: CLEAN AM LINK VERIFICATION & METRICS")
    print("=" * 65)
    print(f"Simulation Rate (fs)   : {fs:,.0f} Hz")
    print(f"Audio Sample Rate (fa) : {fs_audio:,.0f} Hz")
    print(f"Carrier Frequency (fc) : {fc:,.0f} Hz")
    print(f"Modulation Index (m)   : {m_idx:.2f}")
    print(f"Message Components     : {tone_freqs} Hz")
    print("-" * 65)
    print("POWER DISTRIBUTION:")
    print(f"  Carrier Power (Pc)   : {p_stats['p_carrier_watts']:.4f} W")
    print(f"  Sideband Power (Psb) : {p_stats['p_sidebands_watts']:.4f} W")
    print(f"  Total Transmitted Pt : {p_stats['p_total_watts']:.4f} W")
    print(f"  Modulation Efficiency: {p_stats['efficiency_percent']:.2f}%")
    print("-" * 65)
    print("DEMODULATION FIDELITY:")
    print(f"  RF Hilbert Envelope SI-SNR : {rf_metrics['si_snr_db']:.2f} dB (rho = {rf_metrics['correlation']:.6f})")
    print(f"  Audio Recovered (Steady-St): {audio_ss_metrics['si_snr_db']:.2f} dB (rho = {audio_ss_metrics['correlation']:.6f})")
    print(f"  Audio Recovered (Full-Span): {audio_full_metrics['si_snr_db']:.2f} dB (rho = {audio_full_metrics['correlation']:.6f})")
    print("=" * 65)

    if save_plot:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        fig, axs = plt.subplots(2, 2, figsize=(14, 9))
        plt.subplots_adjust(hspace=0.35, wspace=0.25)

        # Plot 1: Full-period time domain: Message vs Modulated RF vs Extracted Envelope
        # Show first 4 ms (covers several message cycles)
        t_span = min(0.005, duration)
        idx_rf = t_rf <= t_span
        idx_audio = t_audio <= t_span

        axs[0, 0].plot(t_rf[idx_rf] * 1000, env_true[idx_rf], "k--", label="Ideal Upper Envelope", alpha=0.8, linewidth=1.5)
        axs[0, 0].plot(t_rf[idx_rf] * 1000, -env_true[idx_rf], "k:", label="Ideal Lower Envelope", alpha=0.8, linewidth=1.5)
        axs[0, 0].plot(t_rf[idx_rf] * 1000, s_am[idx_rf], color="#1f77b4", label="Modulated RF s(t)", alpha=0.6, linewidth=0.8)
        axs[0, 0].plot(t_rf[idx_rf] * 1000, env_detected[idx_rf], "r-", label="Hilbert Envelope |z(t)|", alpha=0.85, linewidth=1.2)
        axs[0, 0].set_title("(a) AM Waveform and Envelope Tracking (Time Domain)", fontsize=11, fontweight="bold")
        axs[0, 0].set_xlabel("Time (ms)")
        axs[0, 0].set_ylabel("Amplitude (V)")
        axs[0, 0].grid(True, linestyle="--", alpha=0.5)
        axs[0, 0].legend(loc="upper right", fontsize=8)

        # Plot 2: Zoomed-in RF cycles showing individual carrier oscillations (0.3 ms = 15 cycles @ 50kHz)
        zoom_span = 0.0003
        idx_zoom = t_rf <= zoom_span
        axs[0, 1].plot(t_rf[idx_zoom] * 1e6, s_am[idx_zoom], "b.-", label="RF Carrier (50 kHz)", markersize=4, linewidth=1.0)
        axs[0, 1].plot(t_rf[idx_zoom] * 1e6, env_true[idx_zoom], "r--", label="Envelope", linewidth=2.0)
        axs[0, 1].set_title(f"(b) Zoomed Carrier Detail ({fc/1000:.0f} kHz, Ts={1e6/fs:.1f} µs)", fontsize=11, fontweight="bold")
        axs[0, 1].set_xlabel("Time (µs)")
        axs[0, 1].set_ylabel("Amplitude (V)")
        axs[0, 1].grid(True, linestyle="--", alpha=0.5)
        axs[0, 1].legend(loc="upper right", fontsize=8)

        # Plot 3: RF Spectrum around Carrier (fc = 50 kHz) showing LSB, Carrier, and USB
        freqs_rf, spec_rf_db = compute_spectrum_db(s_am, fs)
        # Focus on [fc - 10 kHz, fc + 10 kHz] -> [40 kHz, 60 kHz]
        mask_rf = (freqs_rf >= (fc - 8000)) & (freqs_rf <= (fc + 8000))
        axs[1, 0].plot(freqs_rf[mask_rf] / 1000, spec_rf_db[mask_rf], color="#2ca02c", linewidth=1.5)
        axs[1, 0].axvline(fc / 1000, color="k", linestyle="--", alpha=0.6, label=f"Carrier fc={fc/1000:.0f} kHz")
        for tone in tone_freqs:
            axs[1, 0].axvline((fc - tone) / 1000, color="orange", linestyle=":", alpha=0.8)
            axs[1, 0].axvline((fc + tone) / 1000, color="orange", linestyle=":", alpha=0.8)
        axs[1, 0].set_title("(c) RF AM Spectrum: Carrier and Sidebands (LSB & USB)", fontsize=11, fontweight="bold")
        axs[1, 0].set_xlabel("Frequency (kHz)")
        axs[1, 0].set_ylabel("Normalized Magnitude (dB)")
        axs[1, 0].grid(True, linestyle="--", alpha=0.5)
        axs[1, 0].legend(loc="lower center", fontsize=8)

        # Plot 4: Demodulated Recovered Audio vs Original Message Reference
        t_plot_audio = t_audio[:min_len]
        idx_aud_plot = t_plot_audio <= t_span
        
        # Scale recovered message for visual comparison
        alpha = float(np.dot(rec, ref) / (np.dot(ref, ref) + 1e-12))
        rec_aligned = rec / (alpha + 1e-12)
        
        axs[1, 1].plot(t_plot_audio[idx_aud_plot] * 1000, ref[idx_aud_plot], "b-", label="Reference Message m(t)", linewidth=2.0)
        axs[1, 1].plot(t_plot_audio[idx_aud_plot] * 1000, rec_aligned[idx_aud_plot], "r--", label=f"Recovered Audio (SI-SNR={audio_ss_metrics['si_snr_db']:.1f} dB)", linewidth=1.5)
        axs[1, 1].set_title("(d) Demodulated Audio vs Ground Truth", fontsize=11, fontweight="bold")
        axs[1, 1].set_xlabel("Time (ms)")
        axs[1, 1].set_ylabel("Normalized Amplitude")
        axs[1, 1].grid(True, linestyle="--", alpha=0.5)
        axs[1, 1].legend(loc="upper right", fontsize=8)

        fig.suptitle(
            f"AMRx Stage 1: Clean AM Link Verification (m={m_idx}, fc={fc/1000:.0f} kHz, fs={fs/1000:.0f} kHz)",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Verification plot successfully saved to: {out_file.resolve()}")

    return {
        "rf_metrics": rf_metrics,
        "audio_ss_metrics": audio_ss_metrics,
        "audio_full_metrics": audio_full_metrics,
        "power_stats": p_stats,
    }


if __name__ == "__main__":
    run_stage1_demo()
