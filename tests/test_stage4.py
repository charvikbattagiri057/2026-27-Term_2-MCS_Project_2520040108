"""Unit tests for Stage 4: Adaptive Filters (NLMS, RLS, Tone Canceller, Impulse Blanking)."""

import numpy as np
import pytest

from amrx.adaptive import (
    NLMSFilter,
    RLSFilter,
    impulse_blanker,
    run_adaptive_line_enhancer,
    run_adaptive_notch_canceller,
)
from amrx.metrics import compute_si_snr


def test_nlms_system_identification():
    """Verify NLMS accurately identifies an unknown FIR filter system."""
    rng = np.random.default_rng(42)
    n_samples = 2000
    num_taps = 4

    # Unknown plant system
    true_weights = np.array([0.6, -0.4, 0.25, -0.1], dtype=np.float64)
    x = rng.standard_normal(n_samples)
    d = np.convolve(x, true_weights, mode="full")[:n_samples]

    nlms = NLMSFilter(num_taps=num_taps, step_size=0.2)
    y, e, w_hist = nlms.filter(x, d)

    # Check that final weights match true weights closely
    final_weights = w_hist[-1]
    assert np.allclose(final_weights, true_weights, atol=0.03)

    # Final error power should be very small
    final_mse = np.mean(e[-200:]**2)
    assert final_mse < 1e-3


def test_rls_fast_convergence():
    """Verify RLS converges rapidly (within 50 iterations) on stationary system."""
    rng = np.random.default_rng(123)
    n_samples = 500
    num_taps = 3

    true_weights = np.array([0.5, -0.3, 0.2], dtype=np.float64)
    x = rng.standard_normal(n_samples)
    d = np.convolve(x, true_weights, mode="full")[:n_samples]

    rls = RLSFilter(num_taps=num_taps, forgetting_factor=0.99)
    y, e, w_hist = rls.filter(x, d)

    # At iteration 50, RLS should already be close to true weights
    weights_at_50 = w_hist[50]
    assert np.allclose(weights_at_50, true_weights, atol=0.05)


def test_quadrature_tone_canceller_gain():
    """Verify adaptive tone canceller achieves > 15 dB SI-SNR gain on whistle."""
    fs = 8000.0
    duration = 0.1
    N = int(duration * fs)
    t = np.arange(N) / fs

    # Desired audio message: two tones at 500 Hz and 1000 Hz
    s = np.cos(2.0 * np.pi * 500.0 * t) + 0.6 * np.cos(2.0 * np.pi * 1000.0 * t)

    # Interfering whistle at 1500 Hz (SIR = 6 dB)
    whistle = 1.2 * np.cos(2.0 * np.pi * 1500.0 * t + 0.8)
    noisy = s + whistle

    raw_si_snr = compute_si_snr(s[100:-50], noisy[100:-50])

    # Run RLS adaptive canceller
    cleaned_rls, _, _ = run_adaptive_notch_canceller(
        noisy, t, tone_freq_hz=1500.0, method="rls", forgetting_factor=0.992
    )
    rls_si_snr = compute_si_snr(s[150:-50], cleaned_rls[150:-50])

    gain = rls_si_snr - raw_si_snr
    assert gain > 15.0  # Must achieve at least 15 dB cancellation gain


def test_impulse_blanker():
    """Verify impulse blanker flags and interpolates sparse transient spikes."""
    rng = np.random.default_rng(777)
    N = 1000
    clean = np.sin(2.0 * np.pi * 0.02 * np.arange(N))
    noisy = clean.copy()

    # Inject 5 distinct spikes
    spike_locs = [120, 310, 550, 720, 890]
    for loc in spike_locs:
        noisy[loc] += 12.0

    cleaned, mask, stats = impulse_blanker(noisy, threshold_sigma=3.0, margin_samples=2)

    # Verify all spikes detected
    for loc in spike_locs:
        assert mask[loc], f"Spike at {loc} was missed!"

    # Verify SI-SNR significantly improved
    snr_noisy = compute_si_snr(clean, noisy)
    snr_clean = compute_si_snr(clean, cleaned)
    assert snr_clean > snr_noisy + 10.0
