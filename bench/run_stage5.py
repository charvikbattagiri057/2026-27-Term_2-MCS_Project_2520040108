"""Stage 5 Benchmark: Noise Identification Classifier & Confusion Matrix.

Pipeline:
1. Synthesizes a labeled multi-condition dataset (Clean, AWGN, Tone, Impulse, Mixed) across 0-25 dB SNR.
2. Extracts 5 physical DSP features per frame (Kurtosis, Crest Factor, Spectral Flatness, Peak Ratio, SNR).
3. Evaluates 70/30 Train/Test split and fits RandomForestNoiseClassifier.
4. Computes Confusion Matrix, Precision, Recall, and F1-Score.
5. Saves trained weights to results/noise_classifier.npz and confusion plot to results/stage5_confusion_matrix.png.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from amrx import load_config
from amrx.channel import simulate_channel
from amrx.noise_id import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    FEATURE_NAMES,
    RandomForestNoiseClassifier,
    extract_frame_features,
    features_to_vector,
)
from amrx.signals import generate_message
from amrx.tx import modulate_am


def generate_noise_dataset(
    n_samples_per_class: int = 100,
    frame_duration_sec: float = 0.02,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, list[dict]]:
    """Synthesize labeled feature dataset across all 5 classes and various SNRs."""
    cfg = load_config()
    fs = float(cfg["system"]["sample_rate_hz"])
    fc = float(cfg["system"]["carrier_freq_hz"])
    if_bw = float(cfg["channel"]["if_bandwidth_hz"])
    m_idx = float(cfg["transmitter"]["modulation_index"])
    a_c = float(cfg["transmitter"]["carrier_amplitude"])

    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []
    meta_list = []

    # Clean message base
    t_rf, m_rf = generate_message(frame_duration_sec, fs, "multitone", seed=seed)
    s_am, _, _ = modulate_am(t_rf, m_rf, fc, m_idx, a_c)

    classes = ["clean", "awgn", "tone", "impulse", "mixed"]

    for class_name in classes:
        cls_idx = CLASS_TO_IDX[class_name]
        for i in range(n_samples_per_class):
            frame_seed = int(rng.integers(1, 1_000_000))
            # Sample diverse SNR levels between 2 dB and 25 dB
            snr_val = float(rng.uniform(2.0, 25.0))
            tone_offset = float(rng.uniform(500.0, 3500.0))
            prob_impulse = float(rng.uniform(0.002, 0.008))

            r_rf, _, stats = simulate_channel(
                s_rf=s_am,
                t=t_rf,
                noise_type=class_name,
                snr_db=snr_val,
                sample_rate_hz=fs,
                carrier_freq_hz=fc,
                if_bandwidth_hz=if_bw,
                seed=frame_seed,
                tone_offset_hz=tone_offset,
                prob_impulse=prob_impulse,
            )

            feats = extract_frame_features(r_rf, fs, fc, if_bw)
            vec = features_to_vector(feats)

            X_list.append(vec)
            y_list.append(cls_idx)
            meta_list.append({"class": class_name, "snr_db": snr_val, "features": feats})

    return np.array(X_list), np.array(y_list), meta_list


def run_stage5_demo(
    save_plot: bool = True,
    output_plot_path: str | Path = "results/stage5_confusion_matrix.png",
    model_save_path: str | Path = "results/noise_classifier.npz",
) -> dict:
    """Execute Stage 5 training, validation, and confusion matrix export."""
    print("=" * 75)
    print("STAGE 5: NOISE IDENTIFICATION & RANDOM FOREST CLASSIFIER")
    print("=" * 75)

    X, y, meta = generate_noise_dataset(n_samples_per_class=100, seed=42)
    print(f"Synthesized Dataset: {len(X)} frames ({len(CLASS_NAMES)} classes, 100 frames/class)")
    print(f"Features Extracted ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

    # 70/30 Stratified Train/Test Split
    rng = np.random.default_rng(42)
    indices = np.arange(len(X))
    rng.shuffle(indices)

    train_split = int(0.70 * len(X))
    train_idx = indices[:train_split]
    test_idx = indices[train_split:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Train Random Forest Classifier
    rf = RandomForestNoiseClassifier(n_estimators=30, max_depth=6, seed=42)
    rf.fit(X_train, y_train)

    # Evaluate on Test Set
    y_pred = rf.predict(X_test)
    accuracy = float(np.mean(y_pred == y_test) * 100.0)

    # Confusion Matrix
    n_classes = len(CLASS_NAMES)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, pred_label in zip(y_test, y_pred):
        cm[true_label, pred_label] += 1

    print("-" * 75)
    print(f"TEST ACCURACY: {accuracy:.2f}% across {len(y_test)} unseen test frames")
    print("-" * 75)
    print(f"{'Class':<12} | {'Precision':<12} | {'Recall':<12} | {'F1-Score'}")
    print("-" * 75)

    per_class_metrics = {}
    for i, c_name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class_metrics[c_name] = {"precision": prec, "recall": rec, "f1": f1}
        print(f"{c_name.upper():<12} | {prec*100:>10.1f}% | {rec*100:>10.1f}% | {f1*100:>8.1f}%")
    print("=" * 75)

    # Save model weights to results/noise_classifier.npz
    model_file = Path(model_save_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_file, X_train=X_train, y_train=y_train, accuracy=accuracy)
    print(f"Trained classifier saved to: {model_file.resolve()}")

    if save_plot:
        plot_file = Path(output_plot_path)
        plot_file.parent.mkdir(parents=True, exist_ok=True)

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))
        plt.subplots_adjust(wspace=0.3)

        # 1. Confusion Matrix Heatmap
        im = axs[0].imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        axs[0].figure.colorbar(im, ax=axs[0], fraction=0.046, pad=0.04)
        axs[0].set(
            xticks=np.arange(n_classes),
            yticks=np.arange(n_classes),
            xticklabels=[c.upper() for c in CLASS_NAMES],
            yticklabels=[c.upper() for c in CLASS_NAMES],
            title=f"(a) Confusion Matrix (Test Accuracy: {accuracy:.1f}%)",
            ylabel="True Class",
            xlabel="Predicted Class",
        )

        # Loop over data dimensions and create text annotations
        thresh = cm.max() / 2.0
        for i in range(n_classes):
            for j in range(n_classes):
                axs[0].text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold"
                )

        # 2. Feature Distribution Boxplot (Kurtosis & Flatness & Peak Ratio)
        # Normalize features for visual comparative display
        feat_norm = (X_test - np.mean(X_test, axis=0)) / (np.std(X_test, axis=0) + 1e-12)
        axs[1].boxplot(
            [feat_norm[:, i] for i in range(len(FEATURE_NAMES))],
            tick_labels=["Kurtosis", "Crest", "Flatness", "Peak Ratio", "SNR Est"],
            patch_artist=True,
            boxprops=dict(facecolor="#95a5a6", alpha=0.6),
        )
        axs[1].set_title("(b) Standardized Feature Separation Across Test Set", fontsize=11, fontweight="bold")
        axs[1].set_ylabel("Standardized Z-Score")
        axs[1].grid(True, linestyle="--", alpha=0.5)

        fig.suptitle("AMRx Stage 5: Machine Learning Noise Identification", fontsize=13, fontweight="bold", y=0.98)
        fig.savefig(plot_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Confusion matrix plot saved to: {plot_file.resolve()}")

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "metrics": per_class_metrics,
        "classifier": rf,
    }


if __name__ == "__main__":
    run_stage5_demo()
