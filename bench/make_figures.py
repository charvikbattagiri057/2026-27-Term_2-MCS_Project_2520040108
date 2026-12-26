"""Publication Figure Generation Utilities for AMRx Benchmark.

Generates paper-ready figures and tables comparing:
- AI Router vs Fixed Receivers vs Oracle Router
- Confusion Matrix of Noise Classifier
- Ablation Studies (SNR Controller On/Off, Confidence Threshold Sweep)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_system_benchmark(
    results_df_or_records: list[dict],
    save_path: str | Path = "results/paper_fig1_system_performance.png",
):
    """Generate 4-panel publication-grade benchmark figure (SI-SNR vs Channel SNR)."""
    records = results_df_or_records
    noise_types = ["awgn", "tone", "impulse", "mixed"]
    titles = {
        "awgn": "(a) Additive White Gaussian Noise (AWGN)",
        "tone": "(b) Narrowband Tone Interference (+1.5 kHz)",
        "impulse": "(c) Bernoulli-Gaussian Impulse Spikes",
        "mixed": "(d) Multi-Impairment (Mixed Environment)",
    }

    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.25, wspace=0.18)

    coords = {"awgn": (0, 0), "tone": (0, 1), "impulse": (1, 0), "mixed": (1, 1)}

    styles = {
        "Intelligent AI Receiver": ("#2ecc71", "o-", 2.0),
        "Oracle Router": ("#27ae60", "--", 1.2),
        "Fixed Envelope (Baseline)": ("#e74c3c", "s:", 1.5),
        "Fixed NLMS Only": ("#e67e22", "^-.", 1.2),
        "Fixed Neural Only": ("#9b59b6", "v--", 1.2),
    }

    for n_type in noise_types:
        ax = axs[coords[n_type]]
        for method_name, (color, fmt, lw) in styles.items():
            pts = [r for r in records if r["noise_type"] == n_type and r["receiver"] == method_name]
            if not pts:
                continue
            pts = sorted(pts, key=lambda x: x["target_snr_db"])
            xs = [p["target_snr_db"] for p in pts]
            ys = [p["si_snr_db"] for p in pts]
            ax.plot(xs, ys, fmt, color=color, label=method_name, linewidth=lw, markersize=5)

        ax.set_title(titles[n_type], fontsize=11, fontweight="bold")
        ax.set_xlabel("Channel In-Band SNR (dB)", fontsize=9)
        ax.set_ylabel("Demodulated Audio SI-SNR (dB)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(-8, 38)
        if coords[n_type] == (0, 0):
            ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Figure 1: End-to-End Performance of AI-Routed AM Receiver vs Conventional Fixed Receivers",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Paper Figure 1 saved to: {out_file.resolve()}")


def plot_ablations_and_classifier(
    confusion_mat: np.ndarray,
    classes: list[str],
    ablation_records: list[dict],
    conf_sweep_records: list[dict],
    save_path: str | Path = "results/paper_fig2_ablations_and_confusion.png",
):
    """Generate 3-panel figure: Confusion Matrix, SNR Controller Ablation, Confidence Sweep."""
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    plt.subplots_adjust(wspace=0.28)

    # 1. Panel A: Confusion Matrix
    cm_norm = confusion_mat.astype(float) / (confusion_mat.sum(axis=1)[:, np.newaxis] + 1e-12)
    im = axs[0].imshow(cm_norm, interpolation="nearest", cmap="Blues")
    axs[0].set_title("(a) Noise Classifier Confusion Matrix", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    axs[0].set_xticks(tick_marks)
    axs[0].set_xticklabels([c.upper() for c in classes], rotation=45, fontsize=9)
    axs[0].set_yticks(tick_marks)
    axs[0].set_yticklabels([c.upper() for c in classes], fontsize=9)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            color = "white" if val > 0.5 else "black"
            axs[0].text(j, i, f"{val:.0%}", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
    axs[0].set_ylabel("True Channel Noise Class", fontsize=9)
    axs[0].set_xlabel("Predicted Noise Class", fontsize=9)

    # 2. Panel B: SNR Controller Ablation (Controller ON vs Controller OFF)
    snrs = sorted(list(set([r["target_snr_db"] for r in ablation_records])))
    on_pts = [r["si_snr_db"] for r in sorted([r for r in ablation_records if r["controller"] == "ON"], key=lambda x: x["target_snr_db"])]
    off_pts = [r["si_snr_db"] for r in sorted([r for r in ablation_records if r["controller"] == "OFF"], key=lambda x: x["target_snr_db"])]

    axs[1].plot(snrs, on_pts, "g-o", label="Online SNR Controller ON (Adaptive μ, λ)", linewidth=2.0)
    axs[1].plot(snrs, off_pts, "r--s", label="SNR Controller OFF (Fixed μ, λ)", linewidth=1.5)
    axs[1].set_title("(b) Real-Time SNR Controller Ablation", fontsize=11, fontweight="bold")
    axs[1].set_xlabel("Channel In-Band SNR (dB)", fontsize=9)
    axs[1].set_ylabel("Mean Audio SI-SNR (dB)", fontsize=9)
    axs[1].grid(True, linestyle="--", alpha=0.5)
    axs[1].legend(loc="lower right", fontsize=8)

    # 3. Panel C: Confidence Threshold Sweep
    thresh_vals = [r["threshold"] for r in conf_sweep_records]
    acc_vals = [r["routing_accuracy"] for r in conf_sweep_records]
    gain_vals = [r["mean_si_snr"] for r in conf_sweep_records]

    ax3_twin = axs[2].twinx()
    l1 = axs[2].plot(thresh_vals, acc_vals, "b-^", label="Routing Accuracy (%)", linewidth=1.8)
    l2 = ax3_twin.plot(thresh_vals, gain_vals, "m-s", label="Mean SI-SNR (dB)", linewidth=1.8)
    axs[2].set_title("(c) Confidence Threshold Sweep", fontsize=11, fontweight="bold")
    axs[2].set_xlabel("Router Confidence Threshold (τ)", fontsize=9)
    axs[2].set_ylabel("Routing Accuracy (%)", color="b", fontsize=9)
    ax3_twin.set_ylabel("Demodulated SI-SNR (dB)", color="m", fontsize=9)
    axs[2].grid(True, linestyle="--", alpha=0.5)

    lns = l1 + l2
    labs = [l.get_label() for l in lns]
    axs[2].legend(lns, labs, loc="lower center", fontsize=8)

    fig.suptitle(
        "Figure 2: Component Analysis, Confusion Matrix, and Ablations",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Paper Figure 2 saved to: {out_file.resolve()}")
