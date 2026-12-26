"""Real-Time SNR Optimization and Parameter Controller Module for AMRx.

Implements:
1. Online M2M4 Signal-to-Noise Ratio (SNR) Estimator using 2nd and 4th order moments.
2. Dynamic Parameter Controller for NLMS step size mu and RLS forgetting factor lambda.
3. Controller Ablation engine (evaluating system with adaptive control ON vs OFF).

Mathematical Formulation:
-------------------------
1. M2M4 Non-Data-Aided SNR Estimator:
   Let received sample be r(n) = s(n) + w(n), where w(n) ~ Normal(0, sigma_w^2).
   Sample moments over a sliding analysis window:
       M_2 = (1 / N) * sum r^2(n)
       M_4 = (1 / N) * sum r^4(n)

   For a signal with clean kurtosis k_s = E[s^4] / (E[s^2])^2 (for multi-tone/voice k_s ~ 1.5 - 2.0):
       M_2 = P_s + P_n
       M_4 = k_s * P_s^2 + 6 * P_s * P_n + 3 * P_n^2

   Solving quadratic equations for signal power P_s and noise power P_n:
       Discriminant D = 3 * M_2^2 - M_4
       P_s = sqrt( max(0.0, D / (3.0 - k_s)) )
       P_n = max(1e-12, M_2 - P_s)
       SNR_M2M4 = 10 * log10( P_s / P_n )  [dB]

2. Adaptive Parameter Tuning:
   - NLMS Step Size mu(SNR):
       At high SNR: Increase mu to track fast channel variations.
       At low SNR: Decrease mu to suppress gradient noise misadjustment.
       mu(SNR) = mu_min + (mu_max - mu_min) / (1 + exp(-(SNR_dB - 12) / 4))

   - RLS Forgetting Factor lambda(SNR):
       At high SNR: lambda ~ 0.985 (short memory, fast tracking).
       At low SNR: lambda ~ 0.998 (long memory, maximum noise averaging).
       lambda(SNR) = lambda_max - (lambda_max - lambda_min) / (1 + exp(-(SNR_dB - 12) / 4))
"""

from typing import Dict, Any, Tuple
import numpy as np


def estimate_snr_m2m4(
    r: np.ndarray,
    k_s: float = 1.8,
) -> float:
    """Estimate SNR in dB using 2nd and 4th order moments (M2M4 algorithm).

    Parameters
    ----------
    r : np.ndarray
        Received signal samples.
    k_s : float
        Kurtosis of clean message signal (typically 1.5 for single sine, 1.8-2.2 for voice).

    Returns
    -------
    snr_db : float
        Estimated Signal-to-Noise Ratio in dB.
    """
    x = np.asarray(r, dtype=np.float64).flatten()
    n = len(x)
    if n < 16:
        return 15.0

    # Subtract mean (carrier offset)
    x_zm = x - np.mean(x)
    m2 = float(np.mean(x_zm**2))
    m4 = float(np.mean(x_zm**4))

    denom = 3.0 - k_s
    if denom <= 0.0:
        denom = 1.0

    disc = 3.0 * (m2**2) - m4
    if disc <= 0.0:
        # High noise regime (noise dominates 4th moment)
        p_s = 1e-6
        p_n = max(1e-12, m2)
    else:
        p_s = float(np.sqrt(disc / denom))
        p_n = max(1e-12, m2 - p_s)

    snr_linear = p_s / p_n
    snr_db = 10.0 * np.log10(max(1e-3, snr_linear))
    # Bound to physically meaningful range [-10 dB, +40 dB]
    return float(np.clip(snr_db, -10.0, 40.0))


class AdaptiveSNRController:
    """Controls NLMS and RLS hyperparameters online based on real-time SNR estimates."""

    def __init__(
        self,
        mu_range: Tuple[float, float] = (0.02, 0.20),
        lambda_range: Tuple[float, float] = (0.985, 0.998),
        snr_midpoint_db: float = 12.0,
    ):
        self.mu_min, self.mu_max = mu_range
        self.lambda_min, self.lambda_max = lambda_range
        self.snr_mid = snr_midpoint_db

    def compute_parameters(
        self,
        snr_est_db: float,
        enabled: bool = True,
    ) -> Dict[str, float]:
        """Compute optimal step size and forgetting factor.

        If enabled=False (ablation mode), returns fixed nominal defaults.
        """
        if not enabled:
            return {
                "nlms_step_size": 0.08,
                "rls_forgetting_factor": 0.992,
                "controller_enabled": False,
            }

        # Sigmoid transition centered at snr_mid
        sigmoid_val = 1.0 / (1.0 + np.exp(-(snr_est_db - self.snr_mid) / 4.0))

        # At high SNR -> larger mu, smaller lambda
        # At low SNR  -> smaller mu, larger lambda
        mu = self.mu_min + (self.mu_max - self.mu_min) * sigmoid_val
        lam = self.lambda_max - (self.lambda_max - self.lambda_min) * sigmoid_val

        return {
            "nlms_step_size": float(mu),
            "rls_forgetting_factor": float(lam),
            "controller_enabled": True,
            "snr_est_db": snr_est_db,
        }
