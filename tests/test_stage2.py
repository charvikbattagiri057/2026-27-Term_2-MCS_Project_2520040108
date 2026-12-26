"""Unit tests for Stage 2: Channel Noise Models and In-Band SNR Calibration."""

import numpy as np
import pytest
from scipy import stats

from amrx import load_config
from amrx.channel import (
    add_awgn,
    add_tone_interference,
    add_impulse_noise,
    add_mixed_noise,
    simulate_channel,
)
from amrx.signals import generate_message
from amrx.tx import modulate_am


@pytest.fixture
def clean_signal():
    """Fixture providing clean AM transmitted signal."""
    fs = 400000.0
    fc = 50000.0
    duration = 0.1  # 0.1s = 40,000 samples for good statistics
    t, m = generate_message(duration, fs, "multitone", seed=42)
    s_am, _, _ = modulate_am(t, m, fc, 0.7)
    return t, s_am, fs, fc


def test_awgn_in_band_snr_calibration(clean_signal):
    """Verify AWGN is accurately calibrated to in-band IF SNR."""
    t, s_am, fs, fc = clean_signal
    if_bw = 16000.0
    target_snrs = [5.0, 15.0, 25.0]

    for target_snr in target_snrs:
        rng = np.random.default_rng(1234)
        r, n, stats_dict = add_awgn(s_am, target_snr, fs, if_bw, rng)

        # In-band SNR must be within 0.4 dB of target
        assert np.isclose(stats_dict["actual_in_band_snr_db"], target_snr, atol=0.4)
        # AWGN should have excess kurtosis near 0 (kurtosis near 3.0)
        kurt = stats.kurtosis(n)  # scipy returns Fisher's excess kurtosis (normal = 0.0)
        assert np.isclose(kurt, 0.0, atol=0.3)


def test_tone_interference_properties(clean_signal):
    """Verify narrowband tone frequency placement and exact SIR calibration."""
    t, s_am, fs, fc = clean_signal
    target_sir = 12.0
    f_offset = 1500.0
    f_tone = fc + f_offset

    rng = np.random.default_rng(5678)
    r, n, stats_dict = add_tone_interference(s_am, t, target_sir, f_tone, rng)

    # Tone SIR must match within 0.05 dB
    assert np.isclose(stats_dict["actual_in_band_snr_db"], target_sir, atol=0.05)

    # Check FFT peak frequency of the interference alone
    fft_vals = np.abs(np.fft.rfft(n))
    freqs = np.fft.rfftfreq(len(n), d=1.0 / fs)
    peak_freq = freqs[np.argmax(fft_vals)]
    assert np.isclose(peak_freq, f_tone, atol=fs / len(n))


def test_impulse_noise_properties(clean_signal):
    """Verify Bernoulli-Gaussian impulse noise sparsity and heavy-tailed kurtosis."""
    t, s_am, fs, fc = clean_signal
    if_bw = 16000.0
    target_sir = 10.0
    prob_impulse = 0.005

    rng = np.random.default_rng(999)
    r, n, stats_dict = add_impulse_noise(s_am, target_sir, fs, if_bw, rng, prob_impulse)

    # Check sparsity: impulse count should be roughly N * p (40000 * 0.005 = 200)
    expected_count = int(len(s_am) * prob_impulse)
    actual_count = stats_dict["impulse_count"]
    assert abs(actual_count - expected_count) < 3.0 * np.sqrt(expected_count)

    # Impulses create high excess kurtosis (heavy tails, spikiness)
    kurt = stats.kurtosis(n)
    assert kurt > 15.0  # Far higher than Gaussian (0.0)


def test_mixed_noise_power_partitioning(clean_signal):
    """Verify mixed noise scenario partitions power correctly to match overall SNR."""
    t, s_am, fs, fc = clean_signal
    if_bw = 16000.0
    target_snr = 10.0
    f_tone = fc + 1500.0

    rng = np.random.default_rng(333)
    r, n, stats_dict = add_mixed_noise(
        s_am, t, target_snr, fs, if_bw, f_tone, rng,
        awgn_fraction=0.5, tone_fraction=0.3, impulse_fraction=0.2
    )

    # Total in-band SNR should match target within 0.6 dB
    assert np.isclose(stats_dict["actual_in_band_snr_db"], target_snr, atol=0.6)


def test_master_channel_simulator_and_reproducibility(clean_signal):
    """Verify simulate_channel routes correctly and produces reproducible outputs."""
    t, s_am, fs, fc = clean_signal
    if_bw = 16000.0

    # Clean pass-through
    r_clean, n_clean, s_clean = simulate_channel(
        s_am, t, "clean", 20.0, fs, fc, if_bw, seed=42
    )
    assert np.array_equal(r_clean, s_am)
    assert np.all(n_clean == 0.0)

    # Seed reproducibility
    r1, n1, _ = simulate_channel(s_am, t, "awgn", 15.0, fs, fc, if_bw, seed=101)
    r2, n2, _ = simulate_channel(s_am, t, "awgn", 15.0, fs, fc, if_bw, seed=101)
    r3, n3, _ = simulate_channel(s_am, t, "awgn", 15.0, fs, fc, if_bw, seed=102)

    assert np.array_equal(r1, r2)
    assert not np.array_equal(r1, r3)

    # Invalid noise type
    with pytest.raises(ValueError, match="Unsupported noise_type"):
        simulate_channel(s_am, t, "invalid_type", 10.0, fs, fc, if_bw)


def test_scenario_yaml_loading():
    """Verify merging scenario YAML configs."""
    cfg_awgn = load_config(scenario_path="configs/scenarios/awgn.yaml")
    assert cfg_awgn["channel"]["noise_type"] == "awgn"
    assert cfg_awgn["channel"]["snr_db"] == 15.0

    cfg_tone = load_config(scenario_path="configs/scenarios/tone.yaml")
    assert cfg_tone["channel"]["noise_type"] == "tone"
    assert cfg_tone["channel"]["tone_offset_hz"] == 1500.0

    cfg_impulse = load_config(scenario_path="configs/scenarios/impulse.yaml")
    assert cfg_impulse["channel"]["noise_type"] == "impulse"
    assert cfg_impulse["channel"]["prob_impulse"] == 0.005

    cfg_mixed = load_config(scenario_path="configs/scenarios/mixed.yaml")
    assert cfg_mixed["channel"]["noise_type"] == "mixed"
