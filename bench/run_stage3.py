"""Stage 3 Benchmark: Baseline Receivers and Comprehensive Noise Sweep.

Compares 5 baseline receiver configurations across 4 noise types and 7 SNR levels:
1. Envelope Detector (No IF Filter) - Vulnerable to out-of-band noise
2. Envelope Detector (With 16 kHz IF Filter) - Standard broadcast AM
3. Coherent Detector (Ideal, Delta_phi = 0 deg) - Perfectly synchronized carrier
4. Coherent Detector (Phase Error, Delta_phi = 30 deg) - Moderate phase drift
5. Coherent Detector (Phase Error, Delta_phi = 60 deg) - Severe phase mismatch (6 dB loss)

Outputs:
- CSV: results/stage3_sweep.csv
- Plot: results/stage3_baseline_sweep.png
"""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from amrx import load_config
from amrx.channel import simulate_channel
from amrx.metrics import compute_audio_metrics
from amrx.rx import demodulate_am_envelope, demodulate_am_coherent
from amrx.signals import generate_message
from amrx.tx import modulate_am


def run_stage3_sweep(
    output_csv_path: str | Path = "results/stage3_sweep.csv",
    output_plot_path: str | Path = "results/stage3_baseline_sweep.png",
    duration_sec: float = 0.05,
) -> list[dict]:
    """Execute complete grid sweep over noise types x SNRs x baseline receivers."""
    cfg = load_config()

    fs = float(cfg["system"]["sample_rate_hz"])
    fs_audio = float(cfg["system"]["audio_rate_hz"])
    fc = float(cfg["system"]["carrier_freq_hz"])
    seed = int(cfg["system"]["seed"])
    if_bw = float(cfg["channel"]["if_bandwidth_hz"])
    m_idx = float(cfg["transmitter"]["modulation_index"])
    a_c = float(cfg["transmitter"]["carrier_amplitude"])

    # Message reference
    t_rf, m_rf = generate_message(duration_sec, fs, "multitone", seed=seed)
    t_aud, m_aud = generate_message(duration_sec, fs_audio, "multitone", seed=seed)
    s_am, _, _ = modulate_am(t_rf, m_rf, fc, m_idx, a_c)

    noise_types = ["awgn", "tone", "impulse", "mixed"]
    snr_levels = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]

    receiver_configs = [
        {"name": "Envelope (No IF)", "type": "envelope", "use_if": False, "phi_deg": 0.0, "style": "r:o"},
        {"name": "Envelope (With IF)", "type": "envelope", "use_if": True, "phi_deg": 0.0, "style": "b--s"},
        {"name": "Coherent (Ideal, Δφ=0°)", "type": "coherent", "use_if": True, "phi_deg": 0.0, "style": "g-^"},
        {"name": "Coherent (Δφ=30°)", "type": "coherent", "use_if": True, "phi_deg": 30.0, "style": "m-.v"},
        {"name": "Coherent (Δφ=60°)", "type": "coherent", "use_if": True, "phi_deg": 60.0, "style": "k:d"},
    ]

    records = []

    print("=" * 80)
    print("STAGE 3: BASELINE RECEIVERS & NOISE x SNR SWEEP")
    print(f"Sampling Rate: {fs/1000:.0f} kHz | Carrier: {fc/1000:.0f} kHz | IF Bandwidth: {if_bw/1000:.0f} kHz")
    print("=" * 80)

    for n_type in noise_types:
        for snr in snr_levels:
            # Simulate noisy channel
            r_rf, noise, stats = simulate_channel(
                s_rf=s_am,
                t=t_rf,
                noise_type=n_type,
                snr_db=snr,
                sample_rate_hz=fs,
                carrier_freq_hz=fc,
                if_bandwidth_hz=if_bw,
                seed=seed + int(snr * 10),
            )

            for rx_cfg in receiver_configs:
                rx_name = rx_cfg["name"]
                if rx_cfg["type"] == "envelope":
                    _, m_rec = demodulate_am_envelope(
                        s_rf=r_rf,
                        sample_rate_hz=fs,
                        audio_rate_hz=fs_audio,
                        dc_blocking=True,
                        use_if_filter=rx_cfg["use_if"],
                        carrier_freq_hz=fc,
                        if_bandwidth_hz=if_bw,
                    )
                else:  # coherent
                    phi_rad = np.deg2rad(rx_cfg["phi_deg"])
                    _, m_rec = demodulate_am_coherent(
                        s_rf=r_rf,
                        t=t_rf,
                        carrier_freq_hz=fc,
                        sample_rate_hz=fs,
                        audio_rate_hz=fs_audio,
                        phase_error_rad=phi_rad,
                        dc_blocking=True,
                        use_if_filter=rx_cfg["use_if"],
                        if_bandwidth_hz=if_bw,
                    )

                # Trim 4% filter boundary transients for fair steady-state metric
                min_len = min(len(m_aud), len(m_rec))
                trim = max(4, int(0.04 * min_len))
                metrics = compute_audio_metrics(m_aud[trim:-trim], m_rec[trim:-trim])

                row = {
                    "noise_type": n_type,
                    "target_snr_db": snr,
                    "actual_in_band_snr_db": stats["actual_in_band_snr_db"],
                    "receiver": rx_name,
                    "si_snr_db": metrics["si_snr_db"],
                    "correlation": metrics["correlation"],
                    "rmse": metrics["scaled_rmse"],
                }
                records.append(row)

    # Save to CSV
    csv_file = Path(output_csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Full benchmark sweep data saved to: {csv_file.resolve()} ({len(records)} test runs)")

    # Plot 2x2 multi-panel comparison figure
    plot_file = Path(output_plot_path)
    plot_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.25, wspace=0.15)

    titles = {
        "awgn": "AWGN (Thermal Hiss)",
        "tone": "Narrowband Tone (+1.5 kHz)",
        "impulse": "Impulse Noise (Sparks/Bursts)",
        "mixed": "Mixed Impairments",
    }

    sub_coords = {"awgn": (0, 0), "tone": (0, 1), "impulse": (1, 0), "mixed": (1, 1)}

    for n_type in noise_types:
        ax = axs[sub_coords[n_type]]
        for rx_cfg in receiver_configs:
            rx_name = rx_cfg["name"]
            pts = [r for r in records if r["noise_type"] == n_type and r["receiver"] == rx_name]
            x_snr = [p["target_snr_db"] for p in pts]
            y_sisnr = [p["si_snr_db"] for p in pts]
            fmt = rx_cfg["style"]
            ax.plot(x_snr, y_sisnr, fmt[1:], color=fmt[0], label=rx_name, markersize=5, linewidth=1.5)

        ax.set_title(titles[n_type], fontsize=11, fontweight="bold")
        ax.set_xlabel("Channel In-Band SNR (dB)", fontsize=9)
        ax.set_ylabel("Demodulated Audio SI-SNR (dB)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(-10, 40)
        if sub_coords[n_type] == (0, 0):
            ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "AMRx Stage 3: Baseline Receivers Performance Sweep (Envelope vs Coherent with Phase Error)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(plot_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Benchmark plot successfully saved to: {plot_file.resolve()}")

    # Print summary highlights
    print("-" * 80)
    print(f"{'Noise':<9} | {'SNR':<6} | {'Env (No IF)':<14} | {'Env (With IF)':<14} | {'Coherent (0°)':<14} | {'Coherent (60°)'}")
    print("-" * 80)
    for n_type in noise_types:
        for s in [5.0, 15.0, 25.0]:
            p_e_no = next(r["si_snr_db"] for r in records if r["noise_type"] == n_type and r["target_snr_db"] == s and r["receiver"] == "Envelope (No IF)")
            p_e_if = next(r["si_snr_db"] for r in records if r["noise_type"] == n_type and r["target_snr_db"] == s and r["receiver"] == "Envelope (With IF)")
            p_c_0  = next(r["si_snr_db"] for r in records if r["noise_type"] == n_type and r["target_snr_db"] == s and r["receiver"] == "Coherent (Ideal, Δφ=0°)")
            p_c_60 = next(r["si_snr_db"] for r in records if r["noise_type"] == n_type and r["target_snr_db"] == s and r["receiver"] == "Coherent (Δφ=60°)")
            print(f"{n_type.upper():<9} | {s:>4.0f}dB | {p_e_no:>11.2f} dB  | {p_e_if:>11.2f} dB  | {p_c_0:>11.2f} dB  | {p_c_60:>11.2f} dB")
    print("=" * 80)

    return records


if __name__ == "__main__":
    run_stage3_sweep()
