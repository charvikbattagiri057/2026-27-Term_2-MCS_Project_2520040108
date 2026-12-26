"""Benchmark suite for Project 16: trains models, evaluates all receivers
across SNRs and noise types, and saves CSV metrics, JSON trace, and PNG plots.

KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from denoiser import DEFAULT_WEIGHTS_PATH, denoise_audio, train_denoiser
from filters import adaptive_quadrature_notch
from router import DEFAULT_CLF_PATH, SmartRouter, train_classifier
from signal_sim import (
    AUDIO_SAMPLE_RATE,
    CARRIER_FREQ,
    DEFAULT_SEED,
    IF_BANDWIDTH,
    RF_SAMPLE_RATE,
    compute_metrics,
    demodulate_am,
    generate_message,
    inject_noise,
    modulate_am,
    resample_to_rf,
)

ROOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT_DIR / "outputs"


def run_evaluation(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Train AI models, run full multi-noise SNR sweep, and export artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)

    print("=" * 78)
    print("MCS PROJECT 16: AI-BASED ADAPTIVE AM RECEIVER EVALUATION")
    print("=" * 78)

    # 1. Train & save Random Forest classifier
    print("[1/4] Training Random Forest noise classifier...")
    clf_res = train_classifier(save_path=DEFAULT_CLF_PATH, samples_per_class=120, seed=seed)
    print(f"      Classifier Test Accuracy: {clf_res['accuracy']:.1%}")

    # 2. Train & save PyTorch 1D-CNN denoiser
    print("[2/4] Training lightweight PyTorch 1D-CNN denoiser (CPU)...")
    cnn_model = train_denoiser(save_path=DEFAULT_WEIGHTS_PATH, epochs=12, num_clips=60, seed=seed)
    print(f"      Saved weights to: {DEFAULT_WEIGHTS_PATH}")

    router = SmartRouter(classifier=clf_res["classifier"], denoiser=cnn_model, confidence_threshold=0.50)

    # 3. Sweep across noise types and SNRs
    print("[3/4] Running multi-SNR benchmark sweep...")
    noise_types = ["awgn", "tone", "impulse", "mixed"]
    snr_levels = [5.0, 10.0, 15.0, 20.0, 25.0]
    duration = 0.05

    _, m_aud_ref = generate_message(duration, AUDIO_SAMPLE_RATE, "multitone", seed=seed)
    t_rf, m_rf = resample_to_rf(m_aud_ref, AUDIO_SAMPLE_RATE, RF_SAMPLE_RATE)
    s_rf = modulate_am(t_rf, m_rf, CARRIER_FREQ)
    t_aud, clean_demod = demodulate_am(s_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)

    # Skip initial 10 ms transient for steady-state SI-SNR comparison
    steady_idx = int(0.01 * AUDIO_SAMPLE_RATE)
    records = []
    frame_idx = 0

    for n_type in noise_types:
        for snr in snr_levels:
            r_rf, _ = inject_noise(
                s_rf, t_rf, noise_type=n_type, snr_db=snr,
                tone_offset_hz=1500.0, impulse_prob=0.005, seed=seed + int(snr * 13)
            )

            # Baseline 1: Fixed Envelope
            _, m_env = demodulate_am(r_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)
            # Baseline 2: Fixed NLMS
            m_nlms, _ = adaptive_quadrature_notch(m_env, t_aud, tone_freq_hz=1500.0, method="nlms", step_size=0.08)
            # Baseline 3: Fixed 1D-CNN
            m_cnn = denoise_audio(m_env, model=cnn_model)
            # Proposed: AI Smart Router
            ai_res = router.process_frame(r_rf, frame_idx=frame_idx)
            m_ai = ai_res["cleaned_audio"]
            frame_idx += 1

            candidates = {
                "Fixed Envelope": m_env,
                "Fixed NLMS": m_nlms,
                "Fixed 1D-CNN": m_cnn,
                "AI Smart Router": m_ai,
            }
            for rx_name, sig in candidates.items():
                metrics = compute_metrics(clean_demod[steady_idx:], sig[steady_idx:])
                records.append({
                    "noise_type": n_type,
                    "snr_db": snr,
                    "receiver": rx_name,
                    "si_snr_db": metrics["si_snr_db"],
                    "correlation": metrics["correlation"],
                    "rmse": metrics["rmse"],
                    "chosen_path": ai_res["decision"]["chosen_path"] if rx_name == "AI Smart Router" else "-",
                })

    df = pd.DataFrame(records)
    csv_path = OUTPUTS_DIR / "benchmark_metrics.csv"
    df.to_csv(csv_path, index=False)
    router.save_traces(OUTPUTS_DIR / "reasoning_trace.json")

    # 4. Generate Matplotlib PNGs
    print("[4/4] Generating plots in outputs/...")
    _plot_snr_comparison(df, OUTPUTS_DIR / "snr_comparison.png")
    _plot_confusion_matrix(clf_res["confusion_matrix"], clf_res["classes"], clf_res["accuracy"], OUTPUTS_DIR / "confusion_matrix.png")
    _plot_demo_waveform_and_fft(s_rf, t_rf, t_aud, clean_demod, router, OUTPUTS_DIR / "waveform_spectrum_demo.png", seed)

    # Print summary table
    print("\nMEAN SI-SNR (dB) ACROSS SNRs (5 dB - 25 dB):")
    pivot = df.pivot_table(index="noise_type", columns="receiver", values="si_snr_db", aggfunc="mean")
    pivot["AI Gain vs Envelope"] = pivot["AI Smart Router"] - pivot["Fixed Envelope"]
    print(pivot.round(2).to_string())
    print(f"\nArtifacts saved to: {OUTPUTS_DIR}")
    return df


def _plot_snr_comparison(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    noise_types = ["awgn", "tone", "impulse", "mixed"]
    styles = {
        "Fixed Envelope": ("--", "o", "#6c757d"),
        "Fixed NLMS": ("-.", "s", "#fd7e14"),
        "Fixed 1D-CNN": (":", "^", "#6f42c1"),
        "AI Smart Router": ("-", "D", "#0d6efd"),
    }
    for ax, n_type in zip(axes.ravel(), noise_types):
        sub = df[df["noise_type"] == n_type]
        for rx_name, (ls, mk, col) in styles.items():
            rx_df = sub[sub["receiver"] == rx_name].sort_values("snr_db")
            ax.plot(rx_df["snr_db"], rx_df["si_snr_db"], linestyle=ls, marker=mk, color=col, linewidth=2, label=rx_name)
        ax.set_title(f"Channel: {n_type.upper()}", fontweight="bold")
        ax.set_ylabel("SI-SNR (dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("Input Channel SNR (dB)")
    axes[1, 1].set_xlabel("Input Channel SNR (dB)")
    fig.suptitle("AI Smart Router vs. Conventional Fixed AM Receivers", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, classes: list[str], acc: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([c.upper() for c in classes], rotation=25)
    ax.set_yticklabels([c.upper() for c in classes])
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Channel Class")
    ax.set_title(f"Noise Classifier Confusion Matrix (Acc: {acc:.1%})", fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_demo_waveform_and_fft(
    s_rf: np.ndarray, t_rf: np.ndarray, t_aud: np.ndarray, clean_demod: np.ndarray,
    router: SmartRouter, out_path: Path, seed: int
) -> None:
    r_rf, _ = inject_noise(s_rf, t_rf, noise_type="tone", snr_db=10.0, tone_offset_hz=1500.0, seed=seed)
    res = router.process_frame(r_rf, frame_idx=999)
    noisy = res["baseline_audio"]
    cleaned = res["cleaned_audio"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ms = t_aud * 1000.0
    ax1.plot(ms, noisy, color="#dc3545", alpha=0.55, label="Noisy Envelope (10 dB Tone)")
    ax1.plot(ms, clean_demod, color="#198754", linestyle="--", linewidth=1.6, label="Clean Reference")
    ax1.plot(ms, cleaned, color="#0d6efd", linewidth=1.4, label="AI Router Output")
    ax1.set_title("Time-Domain Recovery (Tone @ +1.5 kHz)", fontweight="bold")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    freqs = np.fft.rfftfreq(len(noisy), d=1.0 / AUDIO_SAMPLE_RATE)
    psd_noisy = 20 * np.log10(np.abs(np.fft.rfft(noisy * np.hanning(len(noisy)))) + 1e-9)
    psd_clean = 20 * np.log10(np.abs(np.fft.rfft(cleaned * np.hanning(len(cleaned)))) + 1e-9)
    ax2.plot(freqs, psd_noisy, color="#dc3545", alpha=0.6, label="Noisy Spectrum")
    ax2.plot(freqs, psd_clean, color="#0d6efd", linewidth=1.5, label="AI Router Spectrum")
    ax2.set_title("Audio Spectrum Comparison (Notched Jammer)", fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Magnitude (dB)")
    ax2.set_xlim(0, 4000)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_evaluation()
