"""Unit tests for Stage 3: Baseline Receivers (IF Filtering, Coherent Detection, Phase Error)."""

from pathlib import Path
import csv
import numpy as np
import pytest

from amrx.metrics import compute_audio_metrics, compute_si_snr
from amrx.rx import (
    apply_if_filter,
    demodulate_am_coherent,
    demodulate_am_envelope,
    design_if_filter,
)
from amrx.signals import generate_message
from amrx.tx import modulate_am


@pytest.fixture
def clean_rf_signal():
    """Generate clean RF AM signal for receiver tests."""
    fs = 400000.0
    fs_audio = 8000.0
    fc = 50000.0
    duration = 0.05
    t, m = generate_message(duration, fs, "multitone", seed=42)
    t_aud, m_aud = generate_message(duration, fs_audio, "multitone", seed=42)
    s_am, _, _ = modulate_am(t, m, fc, 0.7)
    return t, s_am, m_aud, fs, fs_audio, fc


def test_if_bandpass_filter_attenuation():
    """Verify IF bandpass filter passes in-band signals and severely attenuates out-of-band signals."""
    fs = 400000.0
    fc = 50000.0
    if_bw = 16000.0  # Passband: [42 kHz, 58 kHz]
    duration = 0.02
    t = np.arange(int(duration * fs)) / fs

    # 1. In-band tone at 51 kHz
    s_in = np.cos(2.0 * np.pi * 51000.0 * t)
    s_in_filt = apply_if_filter(s_in, fs, fc, if_bw)
    p_in_orig = np.mean(s_in**2)
    p_in_filt = np.mean(s_in_filt**2)
    # Insertion loss should be minimal (< 0.5 dB)
    loss_db_in = 10.0 * np.log10(p_in_orig / p_in_filt)
    assert loss_db_in < 0.5

    # 2. Out-of-band tone at 25 kHz (far below 42 kHz)
    s_out = np.cos(2.0 * np.pi * 25000.0 * t)
    s_out_filt = apply_if_filter(s_out, fs, fc, if_bw)
    p_out_orig = np.mean(s_out**2)
    p_out_filt = np.mean(s_out_filt**2)
    attenuation_db_out = 10.0 * np.log10(p_out_orig / (p_out_filt + 1e-12))
    # Attenuation must be strong (> 30 dB)
    assert attenuation_db_out > 30.0


def test_coherent_demodulator_clean_ideal(clean_rf_signal):
    """Verify ideal coherent demodulator (Delta_phi = 0) recovers message with high fidelity."""
    t, s_am, m_aud, fs, fs_audio, fc = clean_rf_signal

    _, m_rec = demodulate_am_coherent(
        s_rf=s_am,
        t=t,
        carrier_freq_hz=fc,
        sample_rate_hz=fs,
        audio_rate_hz=fs_audio,
        phase_error_rad=0.0,
        dc_blocking=True,
    )

    min_len = min(len(m_aud), len(m_rec))
    trim = int(0.05 * min_len)
    metrics = compute_audio_metrics(m_aud[trim:-trim], m_rec[trim:-trim])

    assert metrics["si_snr_db"] > 50.0
    assert metrics["correlation"] > 0.999


def test_coherent_phase_error_attenuation(clean_rf_signal):
    """Verify that carrier phase error attenuates recovered amplitude by cos(Delta_phi)."""
    t, s_am, m_aud, fs, fs_audio, fc = clean_rf_signal

    # Delta_phi = 0 deg: cos(0) = 1.0
    _, m_rec_0 = demodulate_am_coherent(s_am, t, fc, fs, fs_audio, phase_error_rad=0.0)
    # Delta_phi = 60 deg: cos(pi/3) = 0.5 (amplitude halved, power -6.02 dB)
    _, m_rec_60 = demodulate_am_coherent(s_am, t, fc, fs, fs_audio, phase_error_rad=np.pi / 3.0)

    p0 = np.mean(m_rec_0**2)
    p60 = np.mean(m_rec_60**2)
    ratio_db = 10.0 * np.log10(p0 / (p60 + 1e-12))

    # Expected ratio is 20 * log10(1 / 0.5) = 6.02 dB
    assert np.isclose(ratio_db, 6.02, atol=0.2)

    # Delta_phi = 90 deg: Quadrature null effect (cos(pi/2) = 0.0)
    _, m_rec_90 = demodulate_am_coherent(s_am, t, fc, fs, fs_audio, phase_error_rad=np.pi / 2.0)
    p90 = np.mean(m_rec_90**2)
    null_attenuation_db = 10.0 * np.log10(p0 / (p90 + 1e-12))
    assert null_attenuation_db > 40.0  # Signal practically extinguished


def test_sweep_csv_exists_and_valid():
    """Verify the generated sweep CSV has expected dimensions and headers."""
    csv_path = Path("results/stage3_sweep.csv")
    assert csv_path.exists(), "results/stage3_sweep.csv was not created!"

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    # 4 noise types * 7 SNR levels * 5 receivers = 140 rows
    assert len(reader) == 140
    assert "noise_type" in reader[0]
    assert "target_snr_db" in reader[0]
    assert "receiver" in reader[0]
    assert "si_snr_db" in reader[0]

    # Verify no NaN values
    for row in reader:
        assert row["si_snr_db"] != ""
        assert not np.isnan(float(row["si_snr_db"]))
