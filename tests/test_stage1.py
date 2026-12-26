"""Unit tests for Stage 1: Clean AM Link (Modulation, Envelope Detection, Metrics)."""

import pytest
import numpy as np

from amrx import load_config
from amrx.signals import generate_message
from amrx.tx import modulate_am
from amrx.rx import demodulate_am_envelope, detect_envelope_hilbert
from amrx.metrics import compute_si_snr, compute_audio_metrics


def test_message_generation():
    """Verify message generation normalization, length, and Nyquist guard."""
    duration = 0.02
    fs = 400000.0
    t, m = generate_message(
        duration_sec=duration,
        sample_rate_hz=fs,
        message_type="multitone",
        tone_freqs_hz=[500.0, 1000.0, 2000.0],
        seed=42,
    )

    assert len(t) == int(duration * fs)
    assert len(m) == int(duration * fs)
    assert np.isclose(np.max(np.abs(m)), 1.0, atol=1e-6)

    # Test Nyquist limit violation
    with pytest.raises(ValueError, match="exceeds Nyquist limit"):
        generate_message(
            duration_sec=0.01,
            sample_rate_hz=2000.0,  # Nyquist = 1000 Hz
            message_type="tone",
            tone_freqs_hz=[1500.0],  # 1500 > 1000
        )


def test_am_modulation_and_power_distribution():
    """Verify DSB-LC AM modulation formula and power distribution mathematics."""
    fs = 400000.0
    fc = 50000.0
    duration = 0.05
    m_idx = 0.7
    a_c = 1.0

    t, m = generate_message(
        duration_sec=duration,
        sample_rate_hz=fs,
        message_type="tone",
        tone_freqs_hz=[1000.0],
        tone_amplitudes=[1.0],
        tone_phases_rad=[0.0],
    )

    s_am, env_true, stats = modulate_am(
        t=t,
        m_n=m,
        carrier_freq_hz=fc,
        modulation_index=m_idx,
        carrier_amplitude=a_c,
    )

    # Verify no overmodulation occurred (envelope strictly positive)
    assert not stats["overmodulated"]
    assert np.all(env_true >= 0.0)

    # Verify carrier power: Pc = Ac^2 / 2 = 0.5 W
    assert np.isclose(stats["p_carrier_watts"], 0.5, atol=1e-6)

    # Verify message power for a pure sinusoid is 0.5
    # (over integer cycles: 50 cycles of 1 kHz in 0.05s)
    p_m_expected = 0.5
    assert np.isclose(stats["message_power"], p_m_expected, atol=1e-3)

    # Theoretical sideband power: Psb = 0.5 * Ac^2 * m^2 * Pm = 0.5 * 1.0 * 0.49 * 0.5 = 0.1225 W
    psb_expected = 0.5 * (a_c**2) * (m_idx**2) * p_m_expected
    assert np.isclose(stats["p_sidebands_watts"], psb_expected, atol=1e-3)

    # Theoretical efficiency: Psb / (Pc + Psb) = 0.1225 / (0.5 + 0.1225) = 19.678%
    eff_expected = (psb_expected / (0.5 + psb_expected)) * 100.0
    assert np.isclose(stats["efficiency_percent"], eff_expected, atol=1e-2)

    # Negative modulation index rejection
    with pytest.raises(ValueError, match="must be non-negative"):
        modulate_am(t, m, fc, modulation_index=-0.5)


def test_envelope_detection_ideal_recovery():
    """Verify ideal envelope detection produces pristine recovery in clean conditions."""
    fs = 400000.0
    fs_audio = 8000.0
    fc = 50000.0
    duration = 0.05
    m_idx = 0.7

    t_rf, m_rf = generate_message(duration, fs, "multitone", seed=123)
    t_aud, m_aud = generate_message(duration, fs_audio, "multitone", seed=123)

    s_am, env_true, _ = modulate_am(t_rf, m_rf, fc, m_idx)
    env_detected, m_rec_audio = demodulate_am_envelope(
        s_rf=s_am,
        sample_rate_hz=fs,
        audio_rate_hz=fs_audio,
        dc_blocking=True,
    )

    # 1. RF-domain instantaneous envelope check (Hilbert transform)
    # The AC-coupled extracted envelope should correlate with m_rf > 0.9999
    env_ac = env_detected - np.mean(env_detected)
    rf_si_snr = compute_si_snr(m_rf, env_ac)
    assert rf_si_snr > 60.0  # Mathematically near-infinite in floating-point

    # 2. Baseband audio-domain check (excluding filter boundary transients)
    min_len = min(len(m_aud), len(m_rec_audio))
    trim = int(0.05 * min_len)
    audio_ss_si_snr = compute_si_snr(m_aud[trim:-trim], m_rec_audio[trim:-trim])
    assert audio_ss_si_snr > 40.0  # Well exceeds project requirement (>40 dB)

    metrics = compute_audio_metrics(m_aud[trim:-trim], m_rec_audio[trim:-trim])
    assert metrics["correlation"] > 0.999


def test_scale_invariance_of_si_snr():
    """Verify that SI-SNR is strictly invariant under arbitrary linear scaling."""
    rng = np.random.default_rng(42)
    ref = rng.standard_normal(1000)
    noise = 0.05 * rng.standard_normal(1000)
    estimate = ref + noise

    base_si_snr = compute_si_snr(ref, estimate)

    # Scale estimate by arbitrary factors (amplifiers, attenuators)
    scaled_up = 142.5 * estimate
    scaled_down = 0.00031 * estimate

    snr_up = compute_si_snr(ref, scaled_up)
    snr_down = compute_si_snr(ref, scaled_down)

    assert np.isclose(base_si_snr, snr_up, atol=1e-6)
    assert np.isclose(base_si_snr, snr_down, atol=1e-6)


def test_config_loader():
    """Verify loading default.yaml configuration."""
    cfg = load_config()
    assert cfg["system"]["sample_rate_hz"] == 400000.0
    assert cfg["system"]["carrier_freq_hz"] == 50000.0
    assert cfg["system"]["audio_rate_hz"] == 8000.0
    assert cfg["transmitter"]["modulation_index"] == 0.7
