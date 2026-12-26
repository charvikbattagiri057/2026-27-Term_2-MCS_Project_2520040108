"""Unit tests for Stages 5 to 10 (Noise ID, Router, Neural Suppressor, SNR Opt, Audio IO)."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from amrx.adaptive import impulse_blanker
from amrx.metrics import compute_si_snr
from amrx.neural import Conv1DNoiseSuppressor, count_parameters, suppress_audio_neural
from amrx.noise_id import NoiseClassifier, extract_frame_features
from amrx.router import ReasoningTraceLogger, RouterPolicy
from amrx.snr_opt import AdaptiveSNRController, estimate_snr_m2m4
from app.audio_io import save_audio_to_bytes


def test_feature_extraction():
    """Verify DSP feature extraction distinguishes tones, impulses, and Gaussian noise."""
    fs = 400000.0
    N = 4000
    t = np.arange(N) / fs

    # 1. Sinusoidal Tone (should have high Narrowband Peak Ratio)
    tone = np.cos(2.0 * np.pi * 51500.0 * t)
    feats_tone = extract_frame_features(tone, fs, carrier_freq_hz=50000.0)
    assert feats_tone["narrowband_peak_ratio"] > 10.0

    # 2. Gaussian Noise (should have high spectral flatness)
    rng = np.random.default_rng(42)
    awgn = rng.normal(0.0, 1.0, size=N)
    feats_awgn = extract_frame_features(awgn, fs, carrier_freq_hz=50000.0)
    assert feats_awgn["spectral_flatness"] > 0.40

    # 3. Impulses (should have high kurtosis > 4.5)
    impulse_sig = rng.normal(0.0, 0.1, size=N)
    impulse_sig[::200] += 5.0
    feats_imp = extract_frame_features(impulse_sig, fs, carrier_freq_hz=50000.0)
    assert feats_imp["kurtosis"] > 5.0


def test_noise_classifier_and_predictions():
    """Verify Random Forest classifier trains and outputs valid probability distributions."""
    clf = NoiseClassifier(n_estimators=15, random_state=42)
    res = clf.train_on_simulation_data(num_samples_per_class=20)
    assert res["accuracy"] > 0.70

    test_frame = np.ones(1000)
    pred = clf.predict(test_frame, fs=400000.0)
    assert pred["predicted_class"] in NoiseClassifier.CLASSES
    assert 0.0 <= pred["confidence"] <= 1.0
    assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_router_policy_and_trace_logger(tmp_path):
    """Verify router maps classifications to correct processor paths and logs JSONL traces."""
    router = RouterPolicy(confidence_threshold=0.50)
    log_file = tmp_path / "test_trace.jsonl"
    logger = ReasoningTraceLogger(log_file)

    # Tone decision
    tone_pred = {
        "predicted_class": "tone",
        "confidence": 0.95,
        "features": {"narrowband_peak_ratio": 25.0, "kurtosis": 2.8, "spectral_flatness": 0.05, "snr_estimate_db": 10.0, "peak_freq_hz": 1500.0},
    }
    dec_tone = router.decide(tone_pred, frame_idx=0, timestamp_sec=0.0)
    assert "canceller" in dec_tone["chosen_path"]
    logger.log(dec_tone)

    # Impulse decision
    imp_pred = {
        "predicted_class": "impulse",
        "confidence": 0.92,
        "features": {"narrowband_peak_ratio": 1.5, "kurtosis": 18.0, "spectral_flatness": 0.6, "snr_estimate_db": 8.0, "peak_freq_hz": 50000.0},
    }
    dec_imp = router.decide(imp_pred, frame_idx=1, timestamp_sec=0.05)
    assert dec_imp["chosen_path"] == "rf_impulse_blanker"
    logger.log(dec_imp)

    # Verify JSONL trace output
    entries = logger.read_all()
    assert len(entries) == 2
    assert entries[0]["chosen_path"] == dec_tone["chosen_path"]
    assert "reason" in entries[0]


def test_neural_suppressor_architecture():
    """Verify PyTorch Conv1D autoencoder shapes and forward-pass integrity."""
    model = Conv1DNoiseSuppressor(in_channels=1, hidden_dim=16)
    params = count_parameters(model)
    assert 10000 < params < 100000  # Lightweight ~30k params

    # Test tensor of shape (B, 1, L)
    x = torch.randn(2, 1, 512)
    y = model(x)
    assert y.shape == x.shape

    # Test overlap-add wrapper
    audio_sig = np.random.randn(1024)
    out_sig = suppress_audio_neural(audio_sig, model=model, frame_len=512, hop_len=256)
    assert len(out_sig) == len(audio_sig)
    assert not np.isnan(out_sig).any()


def test_m2m4_snr_estimator_and_controller():
    """Verify M2M4 SNR estimator and adaptive parameter controller."""
    rng = np.random.default_rng(42)
    s_clean = np.sin(2.0 * np.pi * 0.1 * np.arange(1000))

    snr_clean = estimate_snr_m2m4(s_clean)
    snr_noisy = estimate_snr_m2m4(s_clean + 1.5 * rng.standard_normal(1000))
    assert snr_clean > snr_noisy

    ctrl = AdaptiveSNRController()
    p_high = ctrl.compute_parameters(snr_est_db=25.0, enabled=True)
    p_low = ctrl.compute_parameters(snr_est_db=5.0, enabled=True)

    # High SNR should give higher step size and lower forgetting factor
    assert p_high["nlms_step_size"] > p_low["nlms_step_size"]
    assert p_high["rls_forgetting_factor"] < p_low["rls_forgetting_factor"]


def test_audio_io():
    """Verify WAV bytes serialization."""
    audio = np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 0.1, 800))
    wav_bytes = save_audio_to_bytes(audio, sample_rate_hz=8000)
    assert len(wav_bytes) > 100
    assert wav_bytes[:4] == b"RIFF"
