"""Receiver module for AMRx.

Implements baseline receiver architectures:
1. IF Bandpass Filtering (intermediate frequency pre-selection).
2. Ideal Envelope Detection via the analytic signal (Hilbert Transform).
3. Synchronous (Coherent) Detection with carrier phase error modeling.
4. Baseband anti-aliasing filtering, DC offset blocking, and decimation.

Mathematical Formulation:
-------------------------
1. IF Bandpass Filtering:
   The incoming antenna signal r(t) contains out-of-band noise.
   An IF filter with center frequency f_c and passband bandwidth B_if passes
   the AM signal while rejecting wideband noise outside [f_c - B_if/2, f_c + B_if/2].

2. Coherent (Synchronous) Demodulation:
   For an AM passband signal:
       s(t) = A_c * [1 + m * m_n(t)] * cos(2 * pi * f_c * t)

   The receiver multiplies s(t) by a local carrier oscillator with phase error Delta_phi:
       v(t) = s(t) * 2 * cos(2 * pi * f_c * t + Delta_phi)
            = A_c * [1 + m * m_n(t)] * [ cos(Delta_phi) + cos(4 * pi * f_c * t + Delta_phi) ]

   After passing through a baseband low-pass filter (cutoff << 2 * f_c):
       v_lpf(t) = A_c * [1 + m * m_n(t)] * cos(Delta_phi)

   After DC blocking:
       m_rec(t) = A_c * m * m_n(t) * cos(Delta_phi)

   Key Insight (Quadrature Null Effect):
       - If Delta_phi = 0 rad (0 deg): Full amplitude recovery (cos(0) = 1.0).
       - If Delta_phi = pi/4 rad (45 deg): 3 dB power attenuation (cos(pi/4) = 0.707).
       - If Delta_phi = pi/2 rad (90 deg): Complete signal extinction (cos(pi/2) = 0.0)!

3. Hilbert Envelope Detection:
       z(t) = s(t) + j * H{s(t)}
       e(t) = |z(t)|
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from scipy import signal


def design_if_filter(
    sample_rate_hz: float,
    carrier_freq_hz: float,
    if_bandwidth_hz: float,
    order: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Design a digital Butterworth bandpass filter centered at fc.

    Parameters
    ----------
    sample_rate_hz : float
        Simulation rate fs (e.g. 400 kHz).
    carrier_freq_hz : float
        Carrier frequency fc (e.g. 50 kHz).
    if_bandwidth_hz : float
        IF passband bandwidth (e.g. 16 kHz, spanning 42 kHz to 58 kHz).
    order : int
        Filter order per side (default: 4th order).

    Returns
    -------
    b, a : np.ndarray
        Filter transfer function coefficients.
    """
    nyq = sample_rate_hz / 2.0
    f_low = max(100.0, carrier_freq_hz - if_bandwidth_hz / 2.0)
    f_high = min(nyq - 100.0, carrier_freq_hz + if_bandwidth_hz / 2.0)

    w_low = f_low / nyq
    w_high = f_high / nyq

    b, a = signal.butter(order, [w_low, w_high], btype="bandpass")
    return b, a


def apply_if_filter(
    s_rf: np.ndarray,
    sample_rate_hz: float,
    carrier_freq_hz: float,
    if_bandwidth_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Filter the RF input using a zero-phase IF bandpass filter.

    Parameters
    ----------
    s_rf : np.ndarray
        Received RF signal array.
    sample_rate_hz : float
        Sampling rate in Hz.
    carrier_freq_hz : float
        Center carrier frequency in Hz.
    if_bandwidth_hz : float
        Passband bandwidth in Hz.
    order : int
        Filter order.

    Returns
    -------
    s_if : np.ndarray
        Bandpass filtered IF signal.
    """
    b, a = design_if_filter(sample_rate_hz, carrier_freq_hz, if_bandwidth_hz, order)
    return signal.filtfilt(b, a, s_rf)


def detect_envelope_hilbert(
    s_rf: np.ndarray,
) -> np.ndarray:
    """Extract instantaneous envelope using the analytic signal via Hilbert transform.

    Parameters
    ----------
    s_rf : np.ndarray
        Received RF signal array.

    Returns
    -------
    envelope : np.ndarray
        Instantaneous envelope |s(t) + j * H{s(t)}|.
    """
    analytic_signal = signal.hilbert(s_rf)
    envelope = np.abs(analytic_signal)
    return envelope


def demodulate_am_envelope(
    s_rf: np.ndarray,
    sample_rate_hz: float,
    audio_rate_hz: float | None = None,
    dc_blocking: bool = True,
    lpf_cutoff_hz: float = 3800.0,
    use_if_filter: bool = False,
    carrier_freq_hz: float = 50000.0,
    if_bandwidth_hz: float = 16000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Demodulate DSB-LC AM signal via envelope detection.

    Parameters
    ----------
    s_rf : np.ndarray
        Received RF passband signal at sample_rate_hz.
    sample_rate_hz : float
        Simulation sample rate in Hz.
    audio_rate_hz : float | None
        Target audio sample rate in Hz.
    dc_blocking : bool
        If True, subtracts the DC offset from the envelope.
    lpf_cutoff_hz : float
        Cutoff frequency for anti-aliasing lowpass filter before decimation.
    use_if_filter : bool
        If True, applies IF bandpass pre-filter before envelope detection.
    carrier_freq_hz : float
        Carrier frequency for IF filter (if use_if_filter is True).
    if_bandwidth_hz : float
        IF passband bandwidth (if use_if_filter is True).

    Returns
    -------
    envelope : np.ndarray
        Full-rate instantaneous envelope at sample_rate_hz.
    m_recovered : np.ndarray
        Recovered audio signal.
    """
    if use_if_filter:
        s_proc = apply_if_filter(s_rf, sample_rate_hz, carrier_freq_hz, if_bandwidth_hz)
    else:
        s_proc = s_rf

    envelope = detect_envelope_hilbert(s_proc)

    if dc_blocking:
        m_rf = envelope - np.mean(envelope)
    else:
        m_rf = envelope.copy()

    if audio_rate_hz is not None and audio_rate_hz != sample_rate_hz:
        decim_factor = int(np.round(sample_rate_hz / audio_rate_hz))
        nyq = sample_rate_hz / 2.0
        norm_cutoff = min(lpf_cutoff_hz, (audio_rate_hz / 2.0) * 0.95) / nyq
        b, a = signal.butter(5, norm_cutoff, btype="low")
        m_filtered = signal.filtfilt(b, a, m_rf)
        m_recovered = signal.resample_poly(m_filtered, 1, decim_factor)
    else:
        m_recovered = m_rf

    return envelope, m_recovered


def demodulate_am_coherent(
    s_rf: np.ndarray,
    t: np.ndarray,
    carrier_freq_hz: float,
    sample_rate_hz: float,
    audio_rate_hz: float | None = None,
    phase_error_rad: float = 0.0,
    dc_blocking: bool = True,
    lpf_cutoff_hz: float = 3800.0,
    use_if_filter: bool = True,
    if_bandwidth_hz: float = 16000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Demodulate DSB-LC AM signal via synchronous (coherent) detection.

    Multiplies by local oscillator: 2 * cos(2 * pi * fc * t + phase_error_rad),
    followed by lowpass filtering and decimation.

    Parameters
    ----------
    s_rf : np.ndarray
        Received RF passband signal.
    t : np.ndarray
        Time array in seconds.
    carrier_freq_hz : float
        Carrier frequency fc in Hz.
    sample_rate_hz : float
        Sampling rate fs in Hz.
    audio_rate_hz : float | None
        Target audio sample rate in Hz.
    phase_error_rad : float
        Local oscillator phase error Delta_phi in radians.
    dc_blocking : bool
        If True, strips residual DC component.
    lpf_cutoff_hz : float
        Cutoff for post-mixer baseband lowpass filter.
    use_if_filter : bool
        If True, applies IF bandpass pre-filter.
    if_bandwidth_hz : float
        IF filter bandwidth in Hz.

    Returns
    -------
    mixed_signal : np.ndarray
        Full-rate mixed signal before baseband filtering.
    m_recovered : np.ndarray
        Demodulated baseband audio signal.
    """
    if use_if_filter:
        s_proc = apply_if_filter(s_rf, sample_rate_hz, carrier_freq_hz, if_bandwidth_hz)
    else:
        s_proc = s_rf

    # Local oscillator with phase offset Delta_phi
    local_carrier = 2.0 * np.cos(2.0 * np.pi * carrier_freq_hz * t + phase_error_rad)
    mixed = s_proc * local_carrier

    # Baseband lowpass filter to remove the 2*fc (100 kHz) component
    nyq = sample_rate_hz / 2.0
    norm_cutoff = min(lpf_cutoff_hz, (audio_rate_hz / 2.0 * 0.95 if audio_rate_hz else lpf_cutoff_hz)) / nyq
    b, a = signal.butter(5, norm_cutoff, btype="low")
    m_baseband = signal.filtfilt(b, a, mixed)

    if dc_blocking:
        m_rf = m_baseband - np.mean(m_baseband)
    else:
        m_rf = m_baseband

    if audio_rate_hz is not None and audio_rate_hz != sample_rate_hz:
        decim_factor = int(np.round(sample_rate_hz / audio_rate_hz))
        m_recovered = signal.resample_poly(m_rf, 1, decim_factor)
    else:
        m_recovered = m_rf

    return mixed, m_recovered
