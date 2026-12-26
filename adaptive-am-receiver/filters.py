"""Classical adaptive filters (NLMS, RLS), quadrature tone canceller,
RF antenna-stage MAD impulse blanker, and M2M4 online SNR controller.

Project 16: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation
KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class NLMSFilter:
    """Normalized Least Mean Squares (NLMS) adaptive filter."""

    def __init__(self, num_taps: int = 2, step_size: float = 0.06, eps: float = 1e-6):
        self.num_taps = num_taps
        self.step_size = step_size
        self.eps = eps
        self.weights = np.zeros(num_taps, dtype=np.float64)

    def filter_signal(
        self, reference_u: np.ndarray, desired_d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run sample-by-sample NLMS adaptation.

        Parameters
        ----------
        reference_u : np.ndarray of shape (N, num_taps)
        desired_d   : np.ndarray of shape (N,)
        """
        n_samples = len(desired_d)
        y_out = np.zeros(n_samples, dtype=np.float64)
        e_out = np.zeros(n_samples, dtype=np.float64)
        w = self.weights.copy()

        for n in range(n_samples):
            u = reference_u[n]
            y = float(np.dot(w, u))
            e = float(desired_d[n]) - y
            norm = float(np.dot(u, u)) + self.eps
            w = w + (self.step_size / norm) * e * u
            y_out[n] = y
            e_out[n] = e

        self.weights = w
        return y_out, e_out, w


class RLSFilter:
    """Recursive Least Squares (RLS) adaptive filter with Riccati matrix updates."""

    def __init__(
        self,
        num_taps: int = 2,
        forgetting_factor: float = 0.992,
        delta: float = 10.0,
    ):
        self.num_taps = num_taps
        self.lam = forgetting_factor
        self.weights = np.zeros(num_taps, dtype=np.float64)
        self.P = delta * np.eye(num_taps, dtype=np.float64)

    def filter_signal(
        self, reference_u: np.ndarray, desired_d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run sample-by-sample RLS adaptation."""
        n_samples = len(desired_d)
        y_out = np.zeros(n_samples, dtype=np.float64)
        e_out = np.zeros(n_samples, dtype=np.float64)
        w = self.weights.copy()
        P = self.P.copy()
        lam = self.lam

        for n in range(n_samples):
            u = reference_u[n]
            Pu = P @ u
            denom = lam + float(np.dot(u, Pu))
            k = Pu / (denom + 1e-12)

            y = float(np.dot(w, u))
            xi = float(desired_d[n]) - y
            w = w + k * xi
            P = (P - np.outer(k, Pu)) / lam
            P = 0.5 * (P + P.T)  # maintain symmetry over long audio clips

            y_out[n] = y
            e_out[n] = float(desired_d[n]) - float(np.dot(w, u))

        self.weights = w
        self.P = P
        return y_out, e_out, w


def adaptive_quadrature_notch(
    audio_sig: np.ndarray,
    t_audio: np.ndarray,
    tone_freq_hz: float = 1500.0,
    method: str = "rls",
    step_size: float = 0.06,
    forgetting_factor: float = 0.992,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cancel a narrowband interfering tone using a 2-tap quadrature synthesizer."""
    n = min(len(audio_sig), len(t_audio))
    d = audio_sig[:n]
    t = t_audio[:n]

    ref = np.column_stack([
        np.cos(2.0 * np.pi * tone_freq_hz * t),
        np.sin(2.0 * np.pi * tone_freq_hz * t),
    ])

    if method.lower() == "nlms":
        flt = NLMSFilter(num_taps=2, step_size=step_size)
    elif method.lower() == "rls":
        flt = RLSFilter(num_taps=2, forgetting_factor=forgetting_factor)
    else:
        raise ValueError(f"Unknown adaptive filter method: {method}")

    est_interference, cleaned_audio, _ = flt.filter_signal(ref, d)
    return cleaned_audio, est_interference


def rf_impulse_blanker(
    r_rf: np.ndarray,
    threshold_sigma: float = 3.0,
    margin_samples: int = 5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Excise impulsive spark transients at the RF antenna stage before IF filtering."""
    x = np.asarray(r_rf, dtype=np.float64).copy()
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    robust_sigma = 1.4826 * mad + 1e-12

    outliers = np.abs(x - med) > (threshold_sigma * robust_sigma)
    mask = outliers.copy()
    if margin_samples > 0 and np.any(outliers):
        kernel = np.ones(2 * margin_samples + 1, dtype=int)
        mask = np.convolve(outliers.astype(int), kernel, mode="same") > 0

    blank_ratio = float(np.mean(mask))
    if np.any(mask) and not np.all(mask):
        idx = np.arange(len(x))
        x[mask] = np.interp(idx[mask], idx[~mask], x[~mask])

    return x, mask, blank_ratio


def estimate_snr_m2m4(sig: np.ndarray) -> float:
    """Non-data-aided M2M4 moment-based SNR estimator (returns dB)."""
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.mean(x)
    m2 = float(np.mean(x ** 2))
    m4 = float(np.mean(x ** 4))
    disc = max(0.0, 2.0 * (m2 ** 2) - m4)
    ps = np.sqrt(disc)
    pn = max(1e-12, m2 - ps)
    snr_lin = max(0.1, ps / pn)
    return float(np.clip(10.0 * np.log10(snr_lin), -5.0, 40.0))


def tune_filter_params(estimated_snr_db: float) -> Tuple[float, float]:
    """Map online SNR estimate to NLMS step size (mu) and RLS forgetting factor (lambda)."""
    snr_clipped = float(np.clip(estimated_snr_db, 5.0, 25.0))
    alpha = (snr_clipped - 5.0) / 20.0  # 0 at 5 dB, 1 at 25 dB
    nlms_mu = 0.12 - alpha * (0.12 - 0.01)
    rls_lambda = 0.985 + alpha * (0.998 - 0.985)
    return float(nlms_mu), float(rls_lambda)
