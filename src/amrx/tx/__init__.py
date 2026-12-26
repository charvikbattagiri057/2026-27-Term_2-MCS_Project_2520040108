"""Transmitter module for AMRx.

Implements Standard Double-Sideband Large Carrier (DSB-LC) Amplitude Modulation,
along with power distribution and modulation efficiency analytics.

Mathematical Formulation:
-------------------------
Transmitted AM Signal:
    s(t) = A_c * [1 + m * m_n(t)] * cos(2 * pi * f_c * t + phi_c)

Where:
    - A_c: Carrier amplitude (Volts)
    - f_c: Carrier frequency (Hz)
    - m: Modulation index (0 < m <= 1.0 for distortionless envelope detection)
    - m_n(t): Normalized message signal (-1.0 <= m_n(t) <= +1.0)
    - phi_c: Initial carrier phase (radians)

Power Distribution:
    P_c  = (A_c^2) / 2                     (Carrier power)
    P_sb = (A_c^2 * m^2 * P_m) / 2         (Total sideband power, LSB + USB)
    P_t  = P_c + P_sb = (A_c^2 / 2) * (1 + m^2 * P_m)  (Total transmitted power)

Where P_m = <m_n(t)^2> is the average power of the normalized message.

Modulation Efficiency (eta):
    eta = P_sb / P_t = (m^2 * P_m) / (1 + m^2 * P_m)
"""

from typing import Dict, Any, Tuple
import numpy as np


def modulate_am(
    t: np.ndarray,
    m_n: np.ndarray,
    carrier_freq_hz: float,
    modulation_index: float = 0.7,
    carrier_amplitude: float = 1.0,
    carrier_phase_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Perform DSB-LC Amplitude Modulation.

    Parameters
    ----------
    t : np.ndarray
        Time array in seconds.
    m_n : np.ndarray
        Normalized message signal with max(|m_n|) <= 1.0.
    carrier_freq_hz : float
        Carrier frequency f_c in Hz.
    modulation_index : float
        Modulation index m. Default: 0.7.
    carrier_amplitude : float
        Carrier peak amplitude A_c. Default: 1.0.
    carrier_phase_rad : float
        Carrier initial phase in radians. Default: 0.0.

    Returns
    -------
    s_am : np.ndarray
        Modulated RF signal s(t).
    envelope_true : np.ndarray
        Instantaneous theoretical envelope: A_c * [1 + m * m_n(t)].
    power_stats : dict
        Dictionary containing carrier power, sideband power, total power, and efficiency.
    """
    if modulation_index < 0.0:
        raise ValueError(f"Modulation index m must be non-negative, got {modulation_index}")

    # Instantaneous envelope
    envelope_true = carrier_amplitude * (1.0 + modulation_index * m_n)

    # Carrier oscillator
    carrier = np.cos(2.0 * np.pi * carrier_freq_hz * t + carrier_phase_rad)

    # AM signal
    s_am = envelope_true * carrier

    # Power metrics
    p_m = float(np.mean(m_n**2))
    p_carrier = 0.5 * (carrier_amplitude**2)
    p_sidebands = 0.5 * (carrier_amplitude**2) * (modulation_index**2) * p_m
    p_total = p_carrier + p_sidebands
    efficiency = p_sidebands / p_total if p_total > 0 else 0.0

    power_stats = {
        "p_carrier_watts": p_carrier,
        "p_sidebands_watts": p_sidebands,
        "p_total_watts": p_total,
        "efficiency_percent": efficiency * 100.0,
        "message_power": p_m,
        "overmodulated": bool(np.any(envelope_true < 0.0)),
    }

    return s_am, envelope_true, power_stats
