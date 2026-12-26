"""Signal synthesis, DSB-LC AM modulation, calibrated channel noise injection,
baseline envelope demodulation, SI-SNR metrics, and in-memory WAV serialization.

Project 16: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation
KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

import io
import wave
from typing import Dict, Tuple

import numpy as np
from scipy import signal as sp_signal

RF_SAMPLE_RATE = 400_000.0
AUDIO_SAMPLE_RATE = 8_000.0
CARRIER_FREQ = 50_000.0
IF_BANDWIDTH = 16_000.0
MOD_INDEX = 0.7
DEFAULT_SEED = 42


def generate_message(
    duration_sec: float = 0.05,
    fs_audio: float = AUDIO_SAMPLE_RATE,
    signal_type: str = "multitone",
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic baseband audio message normalized to [-1, 1]."""
    n_samples = int(round(duration_sec * fs_audio))
    t = np.arange(n_samples, dtype=np.float64) / fs_audio

    if signal_type == "multitone":
        m = (
            0.5 * np.cos(2.0 * np.pi * 500.0 * t)
            + 1.0 * np.cos(2.0 * np.pi * 1000.0 * t)
            + 0.3 * np.cos(2.0 * np.pi * 2000.0 * t)
        )
    elif signal_type == "speech_like":
        rng = np.random.default_rng(seed)
        # Multi-syllable spoken-phrase pattern with changing pitch & formant vowels
        f0 = 145.0 + 35.0 * np.sin(2.0 * np.pi * 1.4 * t) + 15.0 * np.cos(2.0 * np.pi * 3.1 * t)
        phase_f0 = 2.0 * np.pi * np.cumsum(f0) / fs_audio
        formants = (
            0.65 * np.sin(phase_f0)
            + 0.45 * np.sin(2.0 * phase_f0 + 0.3)
            + 0.35 * np.sin(3.5 * phase_f0 + 0.9)
            + 0.20 * np.sin(2.0 * np.pi * (950.0 + 450.0 * np.sin(2.0 * np.pi * 2.5 * t)) * t)
        )
        # Word-like syllable bursts separated by brief natural pauses
        syllable_wave = np.maximum(0.0, np.sin(2.0 * np.pi * 2.2 * t + 0.2)) ** 0.7
        phrase_gate = 0.25 + 0.75 * (np.sin(2.0 * np.pi * 0.45 * t) ** 2)
        breath = rng.normal(0.0, 0.015, size=n_samples)
        m = formants * syllable_wave * phrase_gate + breath
    else:
        raise ValueError(f"Unsupported signal_type: {signal_type}")

    peak = np.max(np.abs(m)) + 1e-12
    m = m / peak
    return t, m


def resample_to_rf(
    m_audio: np.ndarray,
    fs_audio: float = AUDIO_SAMPLE_RATE,
    fs_rf: float = RF_SAMPLE_RATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Polyphase resample baseband audio to the RF simulation rate."""
    ratio = int(round(fs_rf / fs_audio))
    m_rf = sp_signal.resample_poly(m_audio, up=ratio, down=1)
    t_rf = np.arange(len(m_rf), dtype=np.float64) / fs_rf
    return t_rf, m_rf


def modulate_am(
    t_rf: np.ndarray,
    m_rf: np.ndarray,
    fc: float = CARRIER_FREQ,
    mod_index: float = MOD_INDEX,
    ac: float = 1.0,
) -> np.ndarray:
    """DSB-LC Amplitude Modulation: s(t) = Ac * [1 + m * m_n(t)] * cos(2*pi*fc*t)."""
    m_norm = m_rf / (np.max(np.abs(m_rf)) + 1e-12)
    envelope = ac * (1.0 + mod_index * m_norm)
    carrier = np.cos(2.0 * np.pi * fc * t_rf)
    return envelope * carrier


def inject_noise(
    s_rf: np.ndarray,
    t_rf: np.ndarray,
    noise_type: str = "clean",
    snr_db: float = 15.0,
    fs_rf: float = RF_SAMPLE_RATE,
    fc: float = CARRIER_FREQ,
    if_bw: float = IF_BANDWIDTH,
    tone_offset_hz: float = 1500.0,
    impulse_prob: float = 0.005,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Add calibrated in-band IF channel noise to the RF AM waveform."""
    rng = np.random.default_rng(seed)
    p_signal = float(np.mean(s_rf ** 2))
    gamma_if = (2.0 * if_bw) / fs_rf
    snr_lin = 10.0 ** (snr_db / 10.0)

    if noise_type == "clean":
        return s_rf.copy(), {"noise_type": "clean", "target_snr_db": float("inf")}

    if noise_type == "awgn":
        sigma = np.sqrt(p_signal / (snr_lin * gamma_if + 1e-18))
        noise = rng.normal(0.0, sigma, size=len(s_rf))
    elif noise_type == "tone":
        p_tone = p_signal / (snr_lin + 1e-18)
        a_i = np.sqrt(2.0 * p_tone)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        noise = a_i * np.cos(2.0 * np.pi * (fc + tone_offset_hz) * t_rf + phase)
    elif noise_type == "impulse":
        sigma_imp = np.sqrt(p_signal / (impulse_prob * snr_lin * gamma_if + 1e-18))
        spikes = rng.binomial(1, impulse_prob, size=len(s_rf))
        noise = spikes * rng.normal(0.0, sigma_imp, size=len(s_rf))
    elif noise_type == "mixed":
        # 40% AWGN, 30% tone, 30% impulse
        p_noise_total = p_signal / (snr_lin + 1e-18)
        sigma_awgn = np.sqrt((0.4 * p_noise_total) / (gamma_if + 1e-18))
        n_awgn = rng.normal(0.0, sigma_awgn, size=len(s_rf))

        a_i = np.sqrt(2.0 * (0.3 * p_noise_total))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        n_tone = a_i * np.cos(2.0 * np.pi * (fc + tone_offset_hz) * t_rf + phase)

        sigma_imp = np.sqrt((0.3 * p_noise_total) / (impulse_prob * gamma_if + 1e-18))
        n_imp = rng.binomial(1, impulse_prob, size=len(s_rf)) * rng.normal(0.0, sigma_imp, size=len(s_rf))
        noise = n_awgn + n_tone + n_imp
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    r_rf = s_rf + noise
    return r_rf, {
        "noise_type": noise_type,
        "target_snr_db": float(snr_db),
        "signal_power": p_signal,
        "noise_power": float(np.mean(noise ** 2)),
    }


def if_bandpass_filter(
    r_rf: np.ndarray,
    fs_rf: float = RF_SAMPLE_RATE,
    fc: float = CARRIER_FREQ,
    if_bw: float = IF_BANDWIDTH,
) -> np.ndarray:
    """Apply a 4th-order Butterworth IF bandpass filter centered at fc."""
    low = max(100.0, fc - if_bw / 2.0)
    high = min(fs_rf / 2.0 - 100.0, fc + if_bw / 2.0)
    sos = sp_signal.butter(4, [low, high], btype="bandpass", fs=fs_rf, output="sos")
    return sp_signal.sosfiltfilt(sos, r_rf)


def demodulate_am(
    r_rf: np.ndarray,
    fs_rf: float = RF_SAMPLE_RATE,
    fs_audio: float = AUDIO_SAMPLE_RATE,
    fc: float = CARRIER_FREQ,
    if_bw: float = IF_BANDWIDTH,
    use_if_filter: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Demodulate AM via IF bandpass -> Hilbert envelope -> DC block -> decimation."""
    rf_filtered = if_bandpass_filter(r_rf, fs_rf, fc, if_bw) if use_if_filter else r_rf
    analytic = sp_signal.hilbert(rf_filtered)
    envelope = np.abs(analytic)
    envelope_ac = envelope - np.mean(envelope)

    decim = int(round(fs_rf / fs_audio))
    audio = sp_signal.resample_poly(envelope_ac, up=1, down=decim)

    # Smooth audio LPF at 3.8 kHz
    sos_lp = sp_signal.butter(4, 3800.0, btype="lowpass", fs=fs_audio, output="sos")
    audio = sp_signal.sosfiltfilt(sos_lp, audio)
    t_audio = np.arange(len(audio), dtype=np.float64) / fs_audio
    return t_audio, audio


def compute_si_snr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Compute Scale-Invariant Signal-to-Noise Ratio (SI-SNR) in dB."""
    n = min(len(reference), len(estimate))
    s = reference[:n] - np.mean(reference[:n])
    s_hat = estimate[:n] - np.mean(estimate[:n])

    s_energy = float(np.dot(s, s)) + 1e-18
    alpha = float(np.dot(s_hat, s)) / s_energy
    s_target = alpha * s
    e_noise = s_hat - s_target

    target_pow = float(np.dot(s_target, s_target)) + 1e-18
    noise_pow = float(np.dot(e_noise, e_noise)) + 1e-18
    return float(10.0 * np.log10(target_pow / noise_pow))


def compute_metrics(reference: np.ndarray, estimate: np.ndarray) -> Dict[str, float]:
    """Return SI-SNR (dB), Pearson correlation, and scale-aligned RMSE."""
    n = min(len(reference), len(estimate))
    s = reference[:n] - np.mean(reference[:n])
    s_hat = estimate[:n] - np.mean(estimate[:n])

    si_snr = compute_si_snr(s, s_hat)
    corr = float(np.corrcoef(s, s_hat)[0, 1]) if np.std(s) > 1e-12 and np.std(s_hat) > 1e-12 else 0.0

    # Align amplitude for fair RMSE
    scale = float(np.dot(s_hat, s)) / (float(np.dot(s_hat, s_hat)) + 1e-18)
    rmse = float(np.sqrt(np.mean((s - scale * s_hat) ** 2)))
    return {"si_snr_db": si_snr, "correlation": corr, "rmse": rmse}


def audio_to_wav_bytes(audio: np.ndarray, fs_audio: float = AUDIO_SAMPLE_RATE) -> bytes:
    """Serialize a 1-D float audio array into in-memory 16-bit PCM WAV bytes."""
    sig = np.asarray(audio, dtype=np.float64)
    sig = sig - np.mean(sig)
    peak = np.max(np.abs(sig))
    if peak > 1e-9:
        sig = 0.95 * sig / peak
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs_audio))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()
