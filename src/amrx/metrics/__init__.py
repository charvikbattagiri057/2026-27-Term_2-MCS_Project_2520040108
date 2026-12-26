"""Metrics module for AMRx.

Implements scale-invariant evaluation metrics (SI-SNR, SDR, correlation)
ensuring fair comparison across detectors and processors with differing gains.

Mathematical Formulation:
-------------------------
1. Scale-Invariant Signal-to-Noise Ratio (SI-SNR):
   Given reference signal s in R^N and estimated signal s_hat in R^N:
   Zero-mean centering:
       s_0     = s - mean(s)
       s_hat_0 = s_hat - mean(s_hat)

   Orthogonal projection of s_hat_0 onto s_0:
       alpha   = <s_hat_0, s_0> / ||s_0||^2
       s_target = alpha * s_0

   Orthogonal noise/distortion residual:
       e_noise = s_hat_0 - s_target

   SI-SNR:
       SI-SNR = 10 * log10( ||s_target||^2 / (||e_noise||^2 + eps) )  [dB]

2. Pearson Correlation Coefficient:
       rho = <s_0, s_hat_0> / (||s_0|| * ||s_hat_0|| + eps)
"""

from typing import Dict, Any, Tuple
import numpy as np


def compute_si_snr(
    reference: np.ndarray,
    estimate: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute Scale-Invariant Signal-to-Noise Ratio (SI-SNR) in dB.

    Parameters
    ----------
    reference : np.ndarray
        Ground-truth reference signal s.
    estimate : np.ndarray
        Estimated signal s_hat.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    si_snr_db : float
        SI-SNR in decibels (dB).
    """
    ref = np.asarray(reference, dtype=np.float64).flatten()
    est = np.asarray(estimate, dtype=np.float64).flatten()

    min_len = min(len(ref), len(est))
    if min_len == 0:
        return float("-inf")
    ref = ref[:min_len]
    est = est[:min_len]

    # Zero-mean centering to make metric invariant to DC bias
    ref_zm = ref - np.mean(ref)
    est_zm = est - np.mean(est)

    dot_ref_ref = np.sum(ref_zm * ref_zm)
    dot_est_ref = np.sum(est_zm * ref_zm)

    if dot_ref_ref <= eps:
        return float("-inf")

    # Orthogonal projection scale factor alpha
    alpha = dot_est_ref / (dot_ref_ref + eps)
    s_target = alpha * ref_zm
    e_noise = est_zm - s_target

    p_target = np.sum(s_target * s_target)
    p_noise = np.sum(e_noise * e_noise)

    if p_noise <= eps:
        return 100.0  # Numerical ceiling for virtually perfect reconstruction

    si_snr = 10.0 * np.log10(p_target / p_noise)
    return float(si_snr)


def compute_audio_metrics(
    reference: np.ndarray,
    estimate: np.ndarray,
) -> Dict[str, float]:
    """Compute a suite of evaluation metrics between reference and estimate.

    Returns dictionary with:
    - si_snr_db: Scale-invariant SNR in dB
    - correlation: Pearson correlation coefficient [-1.0, 1.0]
    - rmse: Root Mean Square Error after optimal scaling
    """
    ref = np.asarray(reference, dtype=np.float64).flatten()
    est = np.asarray(estimate, dtype=np.float64).flatten()

    min_len = min(len(ref), len(est))
    ref = ref[:min_len]
    est = est[:min_len]

    ref_zm = ref - np.mean(ref)
    est_zm = est - np.mean(est)

    norm_ref = np.linalg.norm(ref_zm)
    norm_est = np.linalg.norm(est_zm)

    si_snr = compute_si_snr(ref, est)

    if norm_ref > 1e-12 and norm_est > 1e-12:
        corr = float(np.dot(ref_zm, est_zm) / (norm_ref * norm_est))
        alpha = float(np.dot(est_zm, ref_zm) / (norm_ref**2))
        scaled_ref = alpha * ref_zm
        rmse = float(np.sqrt(np.mean((est_zm - scaled_ref)**2)))
    else:
        corr = 0.0
        rmse = float("inf")

    return {
        "si_snr_db": si_snr,
        "correlation": corr,
        "scaled_rmse": rmse,
    }
