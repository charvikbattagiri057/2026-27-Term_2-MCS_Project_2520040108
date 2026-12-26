"""Stage 2 Benchmark & Demonstration: Channel Noise Scenarios.

Simulates and compares the 4 physical channel impairment models:
1. Additive White Gaussian Noise (AWGN) - Thermal noise
2. Narrowband Tone Interference - Co-channel continuous-wave jammer
3. Impulse Noise - Bernoulli-Gaussian transient bursts
4. Mixed Noise - Combined multi-impairment environment

Validates:
- Accurate In-Band IF SNR calibration across all noise types
- Time-domain waveform characteristics (spikiness, beating, variance)
- Frequency-domain spectral signatures (flat floor vs sharp peak vs broadband impulses)
- Baseline degradation of standard envelope detection under noise
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from amrx import load_config
from amrx.channel import simulate_channel
from amrx.metrics import compute_audio_metrics
from amrx.rx import demodulate_am_envelope
from amrx.signals import generate_message
from amrx.tx import modulate_am


def compute_spectrum_db(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided normalized FFT spectrum in dB."""
    n = len(x)
    window = np.hanning(n)
    x_win = x * window
    coherent_gain = np.sum(window) / n
    fft_vals = np.fft.rfft(x_win) / (n * coherent_gain)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(fft_vals)
    mag[mag < 1e-12] = 1e-12
    mag_db = 20.0 * np.log10(mag)
    return freqs, mag_db


def run_stage2_demo(
    save_plot: bool = True,
    output_path: str | Path = "results/stage2_channel_noise.png",
) -> dict:
    """Execute all 4 channel scenarios, compare waveforms/spectra, and save plot."""
    base_cfg = load_config()

    fs = float(base_cfg["system"]["sample_rate_hz"])
    fs_audio = float(base_cfg["system"]["audio_rate_hz"])
    fc = float(base_cfg["system"]["carrier_freq_hz"])
    duration = float(base_cfg["system"]["duration_sec"])
    seed = int(base_cfg["system"]["seed"])
    if_bw = float(base_cfg["channel"]["if_bandwidth_hz"])

    m_idx = float(base_cfg["transmitter"]["modulation_index"])
    a_c = float(base_cfg["transmitter"]["carrier_amplitude"])
    tone_freqs = [float(f) for f in base_cfg["transmitter"]["tone_freqs_hz"]]
    tone_amps = [float(a) for a in base_cfg["transmitter"]["tone_amplitudes"]]
    tone_phases = [float(p) for p in base_cfg["transmitter"]["tone_phases_rad"]]

    # 1. Clean Transmitter Baseline
    t_rf, m_rf = generate_message(
        duration, fs, "multitone", tone_freqs, tone_amps, tone_phases, seed
    )
    t_audio, m_audio_ref = generate_message(
        duration, fs_audio, "multitone", tone_freqs, tone_amps, tone_phases, seed
    )
    s_am, env_true, p_stats = modulate_am(t_rf, m_rf, fc, m_idx, a_c)

    scenarios = [
        {"type": "awgn", "snr": 15.0, "title": "AWGN (Thermal Hiss, SNR=15 dB)"},
        {"type": "tone", "snr": 12.0, "title": "Narrowband Tone (+1.5 kHz, SIR=12 dB)"},
        {"type": "impulse", "snr": 10.0, "title": "Impulse Spikes (p=0.5%, SIR=10 dB)"},
        {"type": "mixed", "snr": 10.0, "title": "Mixed Impairments (Total In-Band SNR=10 dB)"},
    ]

    print("=" * 75)
    print("STAGE 2: CHANNEL NOISE GENERATION & IN-BAND SNR VERIFICATION")
    print(f"Carrier fc = {fc/1000:.0f} kHz | IF Bandwidth B_if = {if_bw/1000:.0f} kHz | fs = {fs/1000:.0f} kHz")
    print("=" * 75)
    print(f"{'Scenario':<12} | {'Target SNR':<11} | {'Actual In-Band':<15} | {'Raw Demod SI-SNR':<17} | {'Correlation'}")
    print("-" * 75)

    results = {}
    plot_data = []

    for scen in scenarios:
        n_type = scen["type"]
        snr_target = scen["snr"]

        r_rf, noise, stats = simulate_channel(
            s_rf=s_am,
            t=t_rf,
            noise_type=n_type,
            snr_db=snr_target,
            sample_rate_hz=fs,
            carrier_freq_hz=fc,
            if_bandwidth_hz=if_bw,
            seed=seed,
            tone_offset_hz=1500.0,
            prob_impulse=0.005,
        )

        # Baseline envelope demodulation on the noisy signal (shows degradation)
        _, m_rec_raw = demodulate_am_envelope(
            s_rf=r_rf,
            sample_rate_hz=fs,
            audio_rate_hz=fs_audio,
            dc_blocking=True,
        )

        min_len = min(len(m_audio_ref), len(m_rec_raw))
        trim = max(4, int(0.04 * min_len))
        metrics = compute_audio_metrics(m_audio_ref[trim:-trim], m_rec_raw[trim:-trim])

        results[n_type] = {
            "stats": stats,
            "metrics": metrics,
        }

        print(
            f"{n_type.upper():<12} | {snr_target:>8.1f} dB  | {stats['actual_in_band_snr_db']:>12.2f} dB  | "
            f"{metrics['si_snr_db']:>14.2f} dB  | {metrics['correlation']:>10.4f}"
        )

        plot_data.append({
            "title": scen["title"],
            "type": n_type,
            "r_rf": r_rf,
            "noise": noise,
            "metrics": metrics,
        })

    print("=" * 75)

    if save_plot:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        fig, axs = plt.subplots(4, 2, figsize=(15, 12))
        plt.subplots_adjust(hspace=0.45, wspace=0.22)

        t_span = 0.003  # 3 ms time window
        idx_rf = t_rf <= t_span
        f_span_mask = None

        for row, data in enumerate(plot_data):
            r_rf = data["r_rf"]
            noise = data["noise"]
            title = data["title"]
            metrics = data["metrics"]

            # Time Domain Plot (Left Column)
            axs[row, 0].plot(t_rf[idx_rf] * 1000, s_am[idx_rf], color="lightgray", label="Clean AM s(t)", linewidth=0.8)
            axs[row, 0].plot(t_rf[idx_rf] * 1000, r_rf[idx_rf], color="#1f77b4", label="Noisy r(t)", alpha=0.8, linewidth=0.8)
            axs[row, 0].set_title(f"Time Domain: {title}", fontsize=10, fontweight="bold")
            axs[row, 0].set_xlabel("Time (ms)", fontsize=9)
            axs[row, 0].set_ylabel("Amplitude (V)", fontsize=9)
            axs[row, 0].grid(True, linestyle="--", alpha=0.5)
            axs[row, 0].legend(loc="upper right", fontsize=7)

            # Frequency Domain Spectrum (Right Column)
            freqs, spec_db = compute_spectrum_db(r_rf, fs)
            if f_span_mask is None:
                f_span_mask = (freqs >= (fc - 12000)) & (freqs <= (fc + 12000))

            axs[row, 1].plot(freqs[f_span_mask] / 1000, spec_db[f_span_mask], color="#d62728", linewidth=1.1)
            axs[row, 1].axvline(fc / 1000, color="k", linestyle="--", alpha=0.5, label=f"fc={fc/1000:.0f}kHz")
            axs[row, 1].axvspan((fc - if_bw/2)/1000, (fc + if_bw/2)/1000, color="green", alpha=0.08, label="IF Bandwidth")
            axs[row, 1].set_title(f"RF Spectrum | Raw Demod SI-SNR = {metrics['si_snr_db']:.1f} dB", fontsize=10, fontweight="bold")
            axs[row, 1].set_xlabel("Frequency (kHz)", fontsize=9)
            axs[row, 1].set_ylabel("Normalized PSD (dB)", fontsize=9)
            axs[row, 1].grid(True, linestyle="--", alpha=0.5)
            axs[row, 1].legend(loc="lower right", fontsize=7)

        fig.suptitle(
            "AMRx Stage 2: Channel Impairments in Time & Frequency Domain (IF Bandwidth = 16 kHz)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        fig.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Channel noise verification plot saved to: {out_file.resolve()}")

    return results


if __name__ == "__main__":
    run_stage2_demo()
