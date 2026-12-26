"""Noise Identification Module for AMRx.

Implements per-frame statistical and spectral feature extraction:
1. Kurtosis (4th standardized moment - spikiness/impulsiveness).
2. Crest Factor (Peak-to-RMS ratio).
3. Spectral Flatness (Wiener entropy - tonal vs broadband).
4. Narrowband Peak Ratio (Dominant peak prominence over average spectral floor).
5. Signal-to-Noise Ratio (SNR) estimate.
6. Peak Interferer Frequency detection.

Machine Learning Classifier:
Trains and evaluates a Random Forest classifier mapping extracted features to
noise classes: ['clean', 'awgn', 'tone', 'impulse', 'mixed'].
"""

from typing import Dict, Any, Tuple, List
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


def extract_frame_features(
    frame: np.ndarray,
    fs: float,
    carrier_freq_hz: float = 50000.0,
    if_bandwidth_hz: float = 16000.0,
) -> Dict[str, float]:
    """Extract physical DSP and statistical features from a signal frame.

    Parameters
    ----------
    frame : np.ndarray
        Signal frame (e.g. 1000 - 4000 samples at RF or baseband).
    fs : float
        Sampling rate in Hz.
    carrier_freq_hz : float
        Carrier frequency if operating on RF passband.
    if_bandwidth_hz : float
        IF passband bandwidth.

    Returns
    -------
    features : dict
        Extracted features for ML classification and adaptive filter tuning.
    """
    x = np.asarray(frame, dtype=np.float64).flatten()
    n = len(x)
    if n == 0:
        return {
            "kurtosis": 3.0,
            "crest_factor": 1.414,
            "spectral_flatness": 0.5,
            "narrowband_peak_ratio": 1.0,
            "snr_estimate_db": 20.0,
            "peak_freq_hz": 0.0,
        }

    # 1. Kurtosis (4th standardized moment)
    # Fisher=False returns Pearson's kurtosis (normal distribution = 3.0)
    kurt = float(stats.kurtosis(x, fisher=False))
    if np.isnan(kurt) or np.isinf(kurt):
        kurt = 3.0

    # 2. Crest Factor: Peak amplitude / RMS
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    crest_factor = float(peak / (rms + 1e-12))

    # 3. Frequency Spectrum & Spectral Features
    window = np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(x * window))**2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # Focus spectrum on IF band if around fc, or entire band
    if carrier_freq_hz > 0 and (carrier_freq_hz + if_bandwidth_hz / 2.0) <= fs / 2.0:
        mask = (freqs >= (carrier_freq_hz - if_bandwidth_hz / 2.0)) & (
            freqs <= (carrier_freq_hz + if_bandwidth_hz / 2.0)
        )
        if np.sum(mask) > 10:
            psd = fft_vals[mask]
            psd_freqs = freqs[mask]
        else:
            psd = fft_vals
            psd_freqs = freqs

        # For peak interferer frequency, mask out the unmodulated carrier itself (+- 350 Hz)
        # In DSB-LC AM, message sidebands are Hermitian symmetric: |S(fc + df)| == |S(fc - df)|.
        # An unsynchronized tone interferer is asymmetric. Measuring upper vs lower sideband
        # asymmetry isolates the interferer tone even in the presence of strong message sinusoids.
        df_bin = freqs[1] - freqs[0]
        kc = int(round(carrier_freq_hz / df_bin))
        max_k = int(round((if_bandwidth_hz / 2.0) / df_bin))
        min_k = int(round(350.0 / df_bin))

        non_carrier_mask = mask & (np.abs(freqs - carrier_freq_hz) > 350.0)
        if np.sum(non_carrier_mask) > 5:
            nc_psd = fft_vals[non_carrier_mask]
            nc_freqs = freqs[non_carrier_mask]
            nc_peak_idx = int(np.argmax(nc_psd))
            npr = float(nc_psd[nc_peak_idx] / (np.mean(nc_psd) + 1e-18))

            if kc + max_k < len(fft_vals) and kc - max_k >= 0 and max_k > min_k:
                k_range = np.arange(min_k, max_k)
                asym = np.abs(fft_vals[kc + k_range] - fft_vals[kc - k_range])
                best_k_idx = int(np.argmax(asym))
                detected_peak_freq = float(k_range[best_k_idx] * df_bin)
            else:
                detected_peak_freq = float(abs(nc_freqs[nc_peak_idx] - carrier_freq_hz))
        else:
            detected_peak_freq = 1500.0
            npr = float(np.max(psd) / (np.mean(psd) + 1e-18))
    else:
        psd = fft_vals
        psd_freqs = freqs
        peak_idx = int(np.argmax(psd))
        detected_peak_freq = float(psd_freqs[peak_idx])
        npr = float(psd[peak_idx] / (np.mean(psd) + 1e-18))

    # Spectral Flatness Measure (Wiener Entropy): Geometric mean / Arithmetic mean
    psd_safe = np.maximum(psd, 1e-18)
    arithmetic_mean = float(np.mean(psd_safe))
    log_mean = float(np.mean(np.log(psd_safe)))
    geometric_mean = float(np.exp(log_mean))
    spectral_flatness = float(geometric_mean / (arithmetic_mean + 1e-18))
    spectral_flatness = np.clip(spectral_flatness, 0.0, 1.0)

    # 5. SNR Estimate (ratio of in-band signal energy to spectral floor)
    floor_power = float(np.percentile(psd, 25))
    total_power = arithmetic_mean
    snr_est = 10.0 * np.log10(max(1.0, (total_power - floor_power) / (floor_power + 1e-18)))

    return {
        "kurtosis": kurt,
        "crest_factor": crest_factor,
        "spectral_flatness": spectral_flatness,
        "narrowband_peak_ratio": npr,
        "snr_estimate_db": float(snr_est),
        "peak_freq_hz": detected_peak_freq,
    }


class NoiseClassifier:
    """Random Forest Classifier for Automated Radio Noise Identification."""

    CLASSES = ["clean", "awgn", "tone", "impulse", "mixed"]

    def __init__(self, n_estimators: int = 50, random_state: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=8,
            random_state=random_state,
        )
        self.is_trained = False
        self.feature_names = [
            "kurtosis",
            "crest_factor",
            "spectral_flatness",
            "narrowband_peak_ratio",
            "snr_estimate_db",
        ]

    def _features_to_vector(self, feat_dict: Dict[str, float]) -> np.ndarray:
        return np.array([feat_dict[k] for k in self.feature_names], dtype=np.float64)

    def train_on_simulation_data(
        self,
        num_samples_per_class: int = 150,
        fs: float = 400000.0,
        fc: float = 50000.0,
        if_bw: float = 16000.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Synthesize training dataset across all 5 classes and train Random Forest."""
        from amrx.signals import generate_message
        from amrx.tx import modulate_am
        from amrx.channel import simulate_channel

        rng = np.random.default_rng(seed)
        x_list = []
        y_list = []

        duration = 0.02  # 20 ms frames (8,000 samples @ 400 kHz)
        snr_range = [3.0, 6.0, 10.0, 15.0, 20.0, 25.0]

        for cls_idx, c_name in enumerate(self.CLASSES):
            for i in range(num_samples_per_class):
                sub_seed = seed + cls_idx * 1000 + i
                t, m = generate_message(duration, fs, "multitone", seed=sub_seed)
                s_am, _, _ = modulate_am(t, m, fc, modulation_index=float(rng.uniform(0.5, 0.9)))

                snr = float(rng.choice(snr_range))
                tone_off = float(rng.uniform(800.0, 2500.0))
                prob_imp = float(rng.uniform(0.003, 0.008))

                r_rf, _, _ = simulate_channel(
                    s_am, t, c_name, snr, fs, fc, if_bw,
                    seed=sub_seed, tone_offset_hz=tone_off, prob_impulse=prob_imp
                )

                feats = extract_frame_features(r_rf, fs, fc, if_bw)
                x_list.append(self._features_to_vector(feats))
                y_list.append(c_name)

        X = np.array(x_list)
        y = np.array(y_list)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=seed, stratify=y
        )

        self.clf.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.clf.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=self.CLASSES)
        accuracy = float(np.mean(y_test == y_pred))

        return {
            "accuracy": accuracy,
            "confusion_matrix": cm,
            "classes": self.CLASSES,
            "num_train_samples": len(X_train),
            "num_test_samples": len(X_test),
        }

    def predict(
        self,
        frame: np.ndarray,
        fs: float,
        carrier_freq_hz: float = 50000.0,
        if_bandwidth_hz: float = 16000.0,
    ) -> Dict[str, Any]:
        """Predict noise class and return confidence and reasoning trace features."""
        if not self.is_trained:
            # Auto-train with default parameters if not pre-trained
            self.train_on_simulation_data(num_samples_per_class=100, fs=fs, fc=carrier_freq_hz, if_bw=if_bandwidth_hz)

        feats = extract_frame_features(frame, fs, carrier_freq_hz, if_bandwidth_hz)
        vec = self._features_to_vector(feats).reshape(1, -1)

        pred_class = str(self.clf.predict(vec)[0])
        probs = self.clf.predict_proba(vec)[0]
        class_prob_map = {cls_name: float(p) for cls_name, p in zip(self.clf.classes_, probs)}
        confidence = float(class_prob_map[pred_class])

        return {
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": class_prob_map,
            "features": feats,
        }
