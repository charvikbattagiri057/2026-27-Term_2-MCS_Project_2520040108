"""Cognitive sensing feature extractor, scikit-learn Random Forest classifier,
explainable policy router, and JSON reasoning trace logger.

Project 16: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation
KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from denoiser import Conv1DDenoiser, denoise_audio
from filters import adaptive_quadrature_notch, estimate_snr_m2m4, rf_impulse_blanker, tune_filter_params
from signal_sim import (
    AUDIO_SAMPLE_RATE,
    CARRIER_FREQ,
    DEFAULT_SEED,
    IF_BANDWIDTH,
    RF_SAMPLE_RATE,
    demodulate_am,
    generate_message,
    inject_noise,
    modulate_am,
    resample_to_rf,
)

DEFAULT_CLF_PATH = Path(__file__).resolve().parent / "models" / "noise_classifier.joblib"
CLASSES = ["clean", "awgn", "tone", "impulse", "mixed"]
FEATURE_NAMES = [
    "kurtosis",
    "crest_factor",
    "spectral_flatness",
    "narrowband_peak_ratio",
    "sideband_asymmetry_ratio",
    "snr_estimate_db",
]


def extract_rf_features(
    rf_frame: np.ndarray,
    fs_rf: float = RF_SAMPLE_RATE,
    fc: float = CARRIER_FREQ,
    if_bw: float = IF_BANDWIDTH,
) -> Dict[str, float]:
    """Extract physical DSP & statistical features from an RF passband frame."""
    x = np.asarray(rf_frame, dtype=np.float64).ravel()
    n = len(x)
    if n < 32:
        return {k: 0.0 for k in FEATURE_NAMES + ["peak_freq_hz"]}

    # 1. Kurtosis (normal = 3.0, impulses >> 10.0)
    kurt = float(stats.kurtosis(x, fisher=False)) if np.std(x) > 1e-12 else 3.0
    if not np.isfinite(kurt):
        kurt = 3.0

    # 2. Crest factor (Peak / RMS)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest = float(peak / (rms + 1e-12))

    # 3. Passband PSD & DSB-LC Sideband Asymmetry Theorem
    window = np.hanning(n)
    psd_all = np.abs(np.fft.rfft(x * window)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_rf)

    mask = (freqs >= fc - if_bw / 2.0) & (freqs <= fc + if_bw / 2.0)
    psd_if = np.maximum(psd_all[mask], 1e-18)

    # Spectral flatness (Wiener entropy)
    geom_mean = float(np.exp(np.mean(np.log(psd_if))))
    arith_mean = float(np.mean(psd_if))
    sfm = float(np.clip(geom_mean / (arith_mean + 1e-18), 0.0, 1.0))

    # Sideband asymmetry around carrier fc (masks +- 350 Hz around fc)
    df_bin = freqs[1] - freqs[0]
    kc = int(round(fc / df_bin))
    max_k = int(round((if_bw / 2.0) / df_bin))
    min_k = int(round(350.0 / df_bin))

    non_carrier = mask & (np.abs(freqs - fc) > 350.0)
    nc_psd = psd_all[non_carrier]
    npr = float(np.max(nc_psd) / (np.mean(nc_psd) + 1e-18))

    if kc + max_k < len(psd_all) and kc - max_k >= 0 and max_k > min_k:
        k_range = np.arange(min_k, max_k)
        asym = np.abs(psd_all[kc + k_range] - psd_all[kc - k_range])
        best_k = int(k_range[int(np.argmax(asym))])
        detected_tone_hz = float(best_k * df_bin)
        asym_ratio = float(np.max(asym) / (arith_mean + 1e-18))
    else:
        detected_tone_hz = 1500.0
        asym_ratio = 0.0

    # 4. Passband SNR estimate relative to 25th-percentile spectral floor
    floor_pow = float(np.percentile(psd_if, 25))
    snr_est = float(10.0 * np.log10(max(1.0, (arith_mean - floor_pow) / (floor_pow + 1e-18))))

    return {
        "kurtosis": kurt,
        "crest_factor": crest,
        "spectral_flatness": sfm,
        "narrowband_peak_ratio": npr,
        "sideband_asymmetry_ratio": asym_ratio,
        "snr_estimate_db": snr_est,
        "peak_freq_hz": detected_tone_hz,
    }


def train_classifier(
    save_path: Path | str = DEFAULT_CLF_PATH,
    samples_per_class: int = 120,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Synthesize multi-SNR RF frames, train Random Forest, and save via joblib."""
    rng = np.random.default_rng(seed)
    X_list: List[List[float]] = []
    y_list: List[str] = []

    snr_grid = [4.0, 8.0, 12.0, 16.0, 22.0]
    for cls_idx, c_name in enumerate(CLASSES):
        for i in range(samples_per_class):
            sub_seed = seed + cls_idx * 1000 + i
            sig_type = "multitone" if i % 2 == 0 else "speech_like"
            _, m_aud = generate_message(0.05, AUDIO_SAMPLE_RATE, sig_type, seed=sub_seed)
            t_rf, m_rf = resample_to_rf(m_aud, AUDIO_SAMPLE_RATE, RF_SAMPLE_RATE)
            s_rf = modulate_am(t_rf, m_rf, CARRIER_FREQ, mod_index=float(rng.uniform(0.5, 0.9)))

            snr = float(rng.choice(snr_grid))
            tone_off = float(rng.uniform(800.0, 2600.0))
            imp_prob = float(rng.uniform(0.003, 0.008))

            r_rf, _ = inject_noise(
                s_rf, t_rf, c_name, snr,
                tone_offset_hz=tone_off, impulse_prob=imp_prob, seed=sub_seed
            )
            feats = extract_rf_features(r_rf)
            X_list.append([feats[k] for k in FEATURE_NAMES])
            y_list.append(c_name)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)

    clf = RandomForestClassifier(n_estimators=60, max_depth=10, random_state=seed)
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    acc = float(accuracy_score(y_te, y_pred))
    cm = confusion_matrix(y_te, y_pred, labels=CLASSES)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, save_path)

    return {"classifier": clf, "accuracy": acc, "confusion_matrix": cm, "classes": CLASSES}


def load_classifier(clf_path: Path | str = DEFAULT_CLF_PATH) -> RandomForestClassifier:
    """Load persisted Random Forest classifier or train if missing."""
    clf_path = Path(clf_path)
    if not clf_path.exists():
        return train_classifier(save_path=clf_path)["classifier"]
    return joblib.load(clf_path)


class SmartRouter:
    """Explainable Cognitive Policy Router with JSON Reasoning Trace."""

    def __init__(
        self,
        classifier: Optional[RandomForestClassifier] = None,
        denoiser: Optional[Conv1DDenoiser] = None,
        confidence_threshold: float = 0.50,
    ):
        self.clf = classifier if classifier is not None else load_classifier()
        self.denoiser = denoiser
        self.confidence_threshold = confidence_threshold
        self.trace_history: List[Dict[str, Any]] = []

    def classify_and_decide(
        self,
        rf_frame: np.ndarray,
        frame_idx: int = 0,
        fs_rf: float = RF_SAMPLE_RATE,
        fc: float = CARRIER_FREQ,
        if_bw: float = IF_BANDWIDTH,
    ) -> Dict[str, Any]:
        """Classify channel noise and select the mathematically optimal DSP path."""
        feats = extract_rf_features(rf_frame, fs_rf, fc, if_bw)
        vec = np.array([[feats[k] for k in FEATURE_NAMES]], dtype=np.float64)

        pred_class = str(self.clf.predict(vec)[0])
        probs = self.clf.predict_proba(vec)[0]
        prob_map = {str(c): round(float(p), 4) for c, p in zip(self.clf.classes_, probs)}
        conf = float(prob_map[pred_class])

        snr_est = feats["snr_estimate_db"]
        kurt = feats["kurtosis"]
        npr = feats["narrowband_peak_ratio"]
        sfm = feats["spectral_flatness"]
        tone_f = float(np.clip(feats["peak_freq_hz"], 300.0, 3800.0))

        if pred_class == "clean" or (conf < self.confidence_threshold and snr_est > 25.0):
            path = "bypass"
            reason = (
                f"Clean channel detected (conf={conf:.1%}, SNR={snr_est:.1f} dB). "
                "Bypassing adaptive filters to guarantee zero misadjustment loss."
            )
            params: Dict[str, Any] = {}
        elif pred_class == "tone":
            path = "rls_notch" if snr_est < 25.0 else "nlms_notch"
            params = {"tone_freq_hz": round(tone_f, 1)}
            reason = (
                f"Narrowband tone interference detected (conf={conf:.1%}, NPR={npr:.1f}) at ~{tone_f:.0f} Hz. "
                f"Routing to {path.upper()} quadrature notch canceller."
            )
        elif pred_class == "impulse":
            if kurt > 5.0:
                path = "rf_impulse_blanker"
                sigma_t = 3.5 if kurt > 12.0 else 3.8
                params = {"threshold_sigma": sigma_t, "margin_samples": 4}
                reason = (
                    f"Excess kurtosis ({kurt:.1f} >> 3.0) indicates spark transients. "
                    f"Routing to RF antenna-stage MAD blanker ({sigma_t:.1f} sigma) before IF filtering."
                )
            else:
                path = "bypass"
                params = {}
                reason = (
                    f"Mild impulsive energy (kurtosis={kurt:.1f} <= 5.0). "
                    "Bypassing RF blanker to preserve AM carrier peaks."
                )
        elif pred_class == "mixed":
            path = "hybrid_cascade"
            params = {"threshold_sigma": 3.5, "margin_samples": 4, "tone_freq_hz": round(tone_f, 1)}
            reason = (
                f"Mixed impairment (kurt={kurt:.1f}, NPR={npr:.1f}, SFM={sfm:.2f}). "
                "Routing to conditional RF MAD blanker + demodulator + adaptive quadrature notch cascade."
            )
        elif pred_class == "awgn":
            if snr_est <= 12.0:
                path = "cnn_denoiser"
                params = {"model": "Conv1DDenoiser"}
                reason = (
                    f"High-power thermal AWGN (SFM={sfm:.2f}, SNR={snr_est:.1f} dB <= 12 dB). "
                    "Routing to 1D-CNN autoencoder for non-linear manifold denoising."
                )
            else:
                path = "bypass"
                params = {}
                reason = (
                    f"Moderate thermal AWGN (SNR={snr_est:.1f} dB > 12 dB). "
                    "Optimal 4th-order Butterworth IF filter selected; avoiding neural overhead."
                )
        else:
            path = "bypass"
            params = {}
            reason = "Fallback to linear IF demodulation."

        decision = {
            "frame_idx": frame_idx,
            "predicted_class": pred_class,
            "confidence": round(conf, 4),
            "probabilities": prob_map,
            "chosen_path": path,
            "parameters": params,
            "reason": reason,
            "features": {k: round(float(v), 4) for k, v in feats.items()},
        }
        self.trace_history.append(decision)
        return decision

    def process_frame(
        self,
        rf_frame: np.ndarray,
        frame_idx: int = 0,
        fs_rf: float = RF_SAMPLE_RATE,
        fs_audio: float = AUDIO_SAMPLE_RATE,
        fc: float = CARRIER_FREQ,
        if_bw: float = IF_BANDWIDTH,
    ) -> Dict[str, Any]:
        """Classify, route, and execute the selected noise-cancellation pipeline."""
        decision = self.classify_and_decide(rf_frame, frame_idx, fs_rf, fc, if_bw)
        path = decision["chosen_path"]

        t_aud, baseline_audio = demodulate_am(rf_frame, fs_rf, fs_audio, fc, if_bw)
        online_snr = estimate_snr_m2m4(baseline_audio)
        nlms_mu, rls_lam = tune_filter_params(online_snr)

        if path == "rf_impulse_blanker":
            r_clean, _, _ = rf_impulse_blanker(
                rf_frame,
                threshold_sigma=decision["parameters"].get("threshold_sigma", 3.0),
                margin_samples=decision["parameters"].get("margin_samples", 5),
            )
            _, out_audio = demodulate_am(r_clean, fs_rf, fs_audio, fc, if_bw)
        elif path in ("rls_notch", "nlms_notch"):
            method = "rls" if path == "rls_notch" else "nlms"
            tone_f = decision["parameters"].get("tone_freq_hz", 1500.0)
            out_audio, _ = adaptive_quadrature_notch(
                baseline_audio, t_aud, tone_freq_hz=tone_f, method=method,
                step_size=max(0.05, nlms_mu), forgetting_factor=rls_lam
            )
        elif path == "cnn_denoiser":
            out_audio = denoise_audio(baseline_audio, model=self.denoiser)
        elif path == "hybrid_cascade":
            kurt = decision["features"].get("kurtosis", 3.0)
            asym_r = decision["features"].get("sideband_asymmetry_ratio", 0.0)
            if kurt > 6.0:
                r_clean, _, _ = rf_impulse_blanker(rf_frame, threshold_sigma=3.5, margin_samples=4)
                t_h, h_audio = demodulate_am(r_clean, fs_rf, fs_audio, fc, if_bw)
            else:
                t_h, h_audio = t_aud, baseline_audio
            if asym_r > 2.5:
                tone_f = decision["parameters"].get("tone_freq_hz", 1500.0)
                out_audio, _ = adaptive_quadrature_notch(
                    h_audio, t_h, tone_freq_hz=tone_f, method="rls", forgetting_factor=rls_lam
                )
            else:
                out_audio = h_audio
        else:
            out_audio = baseline_audio

        decision["online_m2m4_snr_db"] = round(online_snr, 2)
        return {
            "t_audio": t_aud,
            "baseline_audio": baseline_audio,
            "cleaned_audio": out_audio,
            "decision": decision,
        }

    def save_traces(self, path: Path | str) -> None:
        """Save all recorded reasoning traces to a formatted JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.trace_history, f, indent=2)
