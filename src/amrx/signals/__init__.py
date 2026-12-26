"""Signal generation module for AMRx.

Implements baseband message generation (single tone, multitone, or arbitrary audio)
with strictly controlled bandwidth, normalization, and sample-rate conversion between
the audio domain (fs_audio = 8 kHz) and RF simulation domain (fs = 400 kHz).

Mathematical Formulation:
-------------------------
For a multitone message with frequencies f_k, amplitudes A_k, and initial phases phi_k:
    m_raw(t) = sum_k A_k * cos(2 * pi * f_k * t + phi_k)

Normalized message signal:
    m(t) = m_raw(t) / max(|m_raw(t)|)
    such that -1.0 <= m(t) <= +1.0 for all t.

This guarantees that when modulated as:
    s(t) = A_c * [1 + m * m(t)] * cos(2 * pi * f_c * t)
the instantaneous modulation index m accurately controls the envelope variation depth.
"""

from typing import Tuple
import numpy as np
from scipy import signal


def generate_message(
    duration_sec: float,
    sample_rate_hz: float,
    message_type: str = "multitone",
    tone_freqs_hz: list[float] | None = None,
    tone_amplitudes: list[float] | None = None,
    tone_phases_rad: list[float] | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate normalized baseband message signal m(t).

    Parameters
    ----------
    duration_sec : float
        Duration of signal in seconds.
    sample_rate_hz : float
        Sampling rate in Hz (e.g. 400,000 Hz or 8,000 Hz).
    message_type : str
        Type of message: 'tone' or 'multitone'.
    tone_freqs_hz : list[float] | None
        Frequencies of message components. Default: [1000.0] for tone, [500, 1000, 2000] for multitone.
    tone_amplitudes : list[float] | None
        Relative amplitudes for tone components.
    tone_phases_rad : list[float] | None
        Initial phases for tone components.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    t : np.ndarray
        Time vector of shape (N,).
    m : np.ndarray
        Normalized message signal of shape (N,), peak amplitude = 1.0.
    """
    rng = np.random.default_rng(seed)
    num_samples = int(np.round(duration_sec * sample_rate_hz))
    t = np.arange(num_samples) / sample_rate_hz

    if message_type == "tone":
        if tone_freqs_hz is None:
            tone_freqs_hz = [1000.0]
        if tone_amplitudes is None:
            tone_amplitudes = [1.0]
        if tone_phases_rad is None:
            tone_phases_rad = [0.0]
    elif message_type == "multitone":
        if tone_freqs_hz is None:
            tone_freqs_hz = [500.0, 1000.0, 2000.0]
        if tone_amplitudes is None:
            tone_amplitudes = [0.5, 1.0, 0.3]
        if tone_phases_rad is None:
            tone_phases_rad = [0.0, 0.0, 0.0]
    elif message_type == "speech":
        # Realistic speech-like acoustic model (formant filtered with pitch pulses)
        nyq = sample_rate_hz / 2.0
        f_low = 300.0 / nyq
        f_high = min(3400.0, nyq * 0.95) / nyq
        b, a = signal.butter(4, [f_low, f_high], btype="bandpass")
        excitation = rng.standard_normal(num_samples)
        # Add fundamental pitch glottal pulses (~130 Hz)
        pitch_period = int(np.round(sample_rate_hz / 130.0))
        for p in range(0, num_samples, pitch_period):
            width = max(1, int(np.round(sample_rate_hz / 2000.0)))
            excitation[p : min(num_samples, p + width)] += 2.5
        m_raw = signal.filtfilt(b, a, excitation)
        max_val = np.max(np.abs(m_raw))
        m = m_raw / (max_val + 1e-12)
        return t, m
    else:
        raise ValueError(f"Unsupported message_type: '{message_type}'")

    # Verify Nyquist compliance for the given sample rate
    max_f = max(tone_freqs_hz)
    if max_f >= sample_rate_hz / 2.0:
        raise ValueError(
            f"Message frequency {max_f} Hz exceeds Nyquist limit {sample_rate_hz / 2.0} Hz"
        )

    m_raw = np.zeros(num_samples, dtype=np.float64)
    for f_k, a_k, phi_k in zip(tone_freqs_hz, tone_amplitudes, tone_phases_rad):
        m_raw += a_k * np.cos(2.0 * np.pi * f_k * t + phi_k)

    max_val = np.max(np.abs(m_raw))
    if max_val > 1e-12:
        m = m_raw / max_val
    else:
        m = m_raw

    return t, m


def resample_signal(
    x: np.ndarray,
    orig_rate_hz: float,
    target_rate_hz: float,
) -> np.ndarray:
    """Bandlimited resampling using polyphase filtering.

    Parameters
    ----------
    x : np.ndarray
        Input signal.
    orig_rate_hz : float
        Original sample rate.
    target_rate_hz : float
        Target sample rate.

    Returns
    -------
    y : np.ndarray
        Resampled signal.
    """
    if orig_rate_hz == target_rate_hz:
        return x.copy()

    # Calculate rational approximation for resample_poly
    from fractions import Fraction
    frac = Fraction(target_rate_hz / orig_rate_hz).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    return signal.resample_poly(x, up, down)
