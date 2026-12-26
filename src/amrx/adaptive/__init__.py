"""Adaptive Filtering module for AMRx.

Implements:
1. Normalized Least Mean Squares (NLMS) filter (supports both 1D tap-delay line and multi-reference inputs).
2. Recursive Least Squares (RLS) filter (supports both 1D tap-delay line and multi-reference inputs).
3. Adaptive Line Enhancer (ALE) for tone cancellation in broadband/speech signals.
4. Quadrature Reference Adaptive Tone Canceller (Widrow ANC) for narrowband tone interference.
5. Robust Threshold-based Impulse Blanking with linear/spline interpolation.

Mathematical Formulation:
-------------------------
1. NLMS Algorithm:
   Filter output:
       y(n) = w^T(n) * u(n)
   Error estimation:
       e(n) = d(n) - y(n)
   Weight update:
       w(n+1) = w(n) + [mu / (||u(n)||^2 + eps)] * e(n) * u(n)

2. RLS Algorithm:
   Kalman Gain vector:
       k(n) = [P(n-1) * u(n)] / [lambda + u^T(n) * P(n-1) * u(n)]
   A priori error:
       xi(n) = d(n) - w^T(n-1) * u(n)
   Weight update:
       w(n) = w(n-1) + k(n) * xi(n)
   Inverse correlation matrix update:
       P(n) = (1 / lambda) * [P(n-1) - k(n) * u^T(n) * P(n-1)]

3. Adaptive Line Enhancer (ALE):
   Primary:   d(n) = x(n)
   Reference: u(n) = [x(n - Delta), x(n - Delta - 1), ..., x(n - Delta - M + 1)]^T
   Exploits autocorrelation difference between broadband speech and periodic tones.

4. Quadrature Reference Adaptive Tone Canceller:
   Reference vector u(n) = [cos(2*pi*f_0*t(n)), sin(2*pi*f_0*t(n))]^T
   Adaptive weights w = [w_1, w_2]^T track the unknown amplitude A_i and phase phi_i:
       y(n) = w_1 * cos(2*pi*f_0*t) + w_2 * sin(2*pi*f_0*t) ~ i_tone(n)
       e(n) = x(n) - y(n) (cleaned output with zero distortion to other frequencies)

5. Impulse Blanking:
   Robust threshold via Median Absolute Deviation (MAD):
       sigma_mad = 1.4826 * median(|x - median(x)|)
       Threshold = median(x) + k_sigma * sigma_mad
   Detected samples are replaced by linear interpolation across adjacent clean samples.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


class NLMSFilter:
    """Normalized Least Mean Squares (NLMS) adaptive filter."""

    def __init__(self, num_taps: int = 32, step_size: float = 0.1, eps: float = 1e-6):
        self.num_taps = num_taps
        self.step_size = step_size
        self.eps = eps
        self.weights = np.zeros(num_taps, dtype=np.float64)

    def reset(self):
        """Reset filter weights."""
        self.weights = np.zeros(self.num_taps, dtype=np.float64)

    def filter(
        self,
        u_input: np.ndarray,
        d: np.ndarray,
        is_multichannel: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Process input sequence against desired sequence d.

        Parameters
        ----------
        u_input : np.ndarray
            If is_multichannel=False, shape is (N,) representing 1D tap-delay input x(n).
            If is_multichannel=True, shape is (N, num_taps) containing exact reference vectors.
        d : np.ndarray
            Desired target sequence of shape (N,).
        is_multichannel : bool
            Flag indicating whether u_input provides multi-channel reference vectors.

        Returns
        -------
        y : np.ndarray
            Filter output sequence.
        e : np.ndarray
            Error sequence e(n) = d(n) - y(n).
        w_history : np.ndarray
            Weight trajectory of shape (N, num_taps).
        """
        n_samples = len(d)
        y = np.zeros(n_samples, dtype=np.float64)
        e = np.zeros(n_samples, dtype=np.float64)
        w_history = np.zeros((n_samples, self.num_taps), dtype=np.float64)

        w = self.weights.copy()
        buffer = np.zeros(self.num_taps, dtype=np.float64)

        for n in range(n_samples):
            if is_multichannel:
                u_n = u_input[n]
            else:
                buffer[1:] = buffer[:-1]
                buffer[0] = u_input[n]
                u_n = buffer

            y_n = float(np.dot(w, u_n))
            y[n] = y_n

            e_n = float(d[n] - y_n)
            e[n] = e_n

            norm_sq = float(np.dot(u_n, u_n) + self.eps)
            w += (self.step_size / norm_sq) * e_n * u_n
            w_history[n] = w

        self.weights = w
        return y, e, w_history


class RLSFilter:
    """Recursive Least Squares (RLS) adaptive filter."""

    def __init__(self, num_taps: int = 32, forgetting_factor: float = 0.995, delta: float = 0.01):
        self.num_taps = num_taps
        self.lam = forgetting_factor
        self.delta = delta
        self.weights = np.zeros(num_taps, dtype=np.float64)
        self.P = (1.0 / delta) * np.eye(num_taps, dtype=np.float64)

    def reset(self):
        """Reset weights and inverse correlation matrix."""
        self.weights = np.zeros(self.num_taps, dtype=np.float64)
        self.P = (1.0 / self.delta) * np.eye(self.num_taps, dtype=np.float64)

    def filter(
        self,
        u_input: np.ndarray,
        d: np.ndarray,
        is_multichannel: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Process input sequence against desired sequence d.

        Parameters
        ----------
        u_input : np.ndarray
            If is_multichannel=False, shape is (N,) representing 1D tap-delay input x(n).
            If is_multichannel=True, shape is (N, num_taps) containing exact reference vectors.
        d : np.ndarray
            Desired target sequence of shape (N,).
        is_multichannel : bool
            Flag indicating whether u_input provides multi-channel reference vectors.

        Returns
        -------
        y : np.ndarray
            Filter output sequence.
        e : np.ndarray
            Error sequence.
        w_history : np.ndarray
            Weight trajectory of shape (N, num_taps).
        """
        n_samples = len(d)
        y = np.zeros(n_samples, dtype=np.float64)
        e = np.zeros(n_samples, dtype=np.float64)
        w_history = np.zeros((n_samples, self.num_taps), dtype=np.float64)

        w = self.weights.copy()
        P = self.P.copy()
        buffer = np.zeros(self.num_taps, dtype=np.float64)

        for n in range(n_samples):
            if is_multichannel:
                u_n = u_input[n]
            else:
                buffer[1:] = buffer[:-1]
                buffer[0] = u_input[n]
                u_n = buffer

            y_n = float(np.dot(w, u_n))
            y[n] = y_n

            xi_n = float(d[n] - y_n)
            e[n] = xi_n

            # Kalman gain vector: k = (P * u) / (lam + u^T * P * u)
            Pu = np.dot(P, u_n)
            denom = self.lam + np.dot(u_n, Pu)
            k = Pu / denom

            w += k * xi_n
            w_history[n] = w

            # Update inverse correlation matrix P
            P = (P - np.outer(k, Pu)) / self.lam

        self.weights = w
        self.P = P
        return y, e, w_history


def run_adaptive_line_enhancer(
    signal_in: np.ndarray,
    method: str = "nlms",
    num_taps: int = 32,
    delay: int = 8,
    step_size: float = 0.2,
    forgetting_factor: float = 0.995,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run classic Adaptive Line Enhancer (ALE) using decorrelation delay.

    Parameters
    ----------
    signal_in : np.ndarray
        Input signal x(n) containing desired signal + periodic interference.
    method : str
        'nlms' or 'rls'.
    num_taps : int
        Number of adaptive filter taps M.
    delay : int
        Decorrelation delay Delta (samples).
    step_size : float
        Step size mu for NLMS.
    forgetting_factor : float
        Forgetting factor lambda for RLS.

    Returns
    -------
    enhanced_signal : np.ndarray
        Cleaned error signal e(n) = x(n) - y(n).
    predicted_periodic : np.ndarray
        Predicted periodic component y(n).
    w_history : np.ndarray
        Weight evolution trajectory over time.
    """
    n = len(signal_in)
    if delay >= n:
        raise ValueError(f"Delay {delay} cannot exceed signal length {n}")

    d = signal_in.copy()
    x_delayed = np.zeros(n, dtype=np.float64)
    x_delayed[delay:] = signal_in[:-delay]

    if method.lower() == "nlms":
        flt = NLMSFilter(num_taps=num_taps, step_size=step_size)
    elif method.lower() == "rls":
        flt = RLSFilter(num_taps=num_taps, forgetting_factor=forgetting_factor)
    else:
        raise ValueError(f"Unsupported adaptive method '{method}'. Choose 'nlms' or 'rls'.")

    predicted_periodic, enhanced_signal, w_history = flt.filter(x_delayed, d, is_multichannel=False)
    return enhanced_signal, predicted_periodic, w_history


def run_adaptive_notch_canceller(
    signal_in: np.ndarray,
    t: np.ndarray,
    tone_freq_hz: float,
    method: str = "rls",
    step_size: float = 0.08,
    forgetting_factor: float = 0.992,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adaptive Noise Canceller (Widrow ANC) using synthesized quadrature tone references.

    Tracks and subtracts an interfering tone at tone_freq_hz with zero knowledge
    of its initial amplitude or phase.

    Parameters
    ----------
    signal_in : np.ndarray
        Audio signal corrupted by tone interference.
    t : np.ndarray
        Time array in seconds.
    tone_freq_hz : float
        Frequency of the tone to cancel in Hz.
    method : str
        'nlms' or 'rls'.
    step_size : float
        Step size mu for NLMS.
    forgetting_factor : float
        Forgetting factor lambda for RLS.

    Returns
    -------
    cleaned_signal : np.ndarray
        Cleaned signal e(n) with the tone cancelled.
    predicted_tone : np.ndarray
        Estimated tone waveform y(n).
    w_history : np.ndarray
        Evolution of [w_cos, w_sin] weights over time.
    """
    n = len(signal_in)
    # 2-tap quadrature reference: [cos(2*pi*f0*t), sin(2*pi*f0*t)]
    u_quad = np.column_stack([
        np.cos(2.0 * np.pi * tone_freq_hz * t),
        np.sin(2.0 * np.pi * tone_freq_hz * t),
    ])

    if method.lower() == "nlms":
        flt = NLMSFilter(num_taps=2, step_size=step_size)
    elif method.lower() == "rls":
        flt = RLSFilter(num_taps=2, forgetting_factor=forgetting_factor)
    else:
        raise ValueError(f"Unsupported method '{method}'. Choose 'nlms' or 'rls'.")

    predicted_tone, cleaned_signal, w_history = flt.filter(u_quad, signal_in, is_multichannel=True)
    return cleaned_signal, predicted_tone, w_history


def impulse_blanker(
    x: np.ndarray,
    threshold_sigma: float = 3.0,
    margin_samples: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Detect and blank impulsive noise bursts using robust MAD thresholding and interpolation.

    Parameters
    ----------
    x : np.ndarray
        Input noisy signal array.
    threshold_sigma : float
        Multiplier for MAD-based robust standard deviation.
    margin_samples : int
        Number of adjacent samples around each detected spike to blank.

    Returns
    -------
    x_clean : np.ndarray
        Signal with impulse spikes removed and smoothly interpolated.
    mask : np.ndarray
        Boolean mask where True indicates an identified and blanked impulse.
    stats : dict
        Detection diagnostics (count, threshold, blanking percentage).
    """
    x_proc = np.asarray(x, dtype=np.float64).copy()
    n = len(x_proc)

    med = np.median(x_proc)
    abs_dev = np.abs(x_proc - med)
    mad = float(np.median(abs_dev))
    sigma_robust = float(1.4826 * mad + 1e-12)
    threshold = float(threshold_sigma * sigma_robust)

    raw_mask = abs_dev > threshold

    mask = raw_mask.copy()
    for shift in range(1, margin_samples + 1):
        mask[:-shift] |= raw_mask[shift:]
        mask[shift:] |= raw_mask[:-shift]

    clean_indices = np.where(~mask)[0]
    blanked_indices = np.where(mask)[0]

    if len(clean_indices) > 2 and len(blanked_indices) > 0:
        x_proc[blanked_indices] = np.interp(
            blanked_indices, clean_indices, x_proc[clean_indices]
        )

    stats = {
        "num_impulses_detected": int(np.sum(raw_mask)),
        "samples_blanked": int(np.sum(mask)),
        "blanking_percentage": float((np.sum(mask) / n) * 100.0),
        "robust_sigma": float(sigma_robust),
        "threshold": float(threshold),
    }

    return x_proc, mask, stats
