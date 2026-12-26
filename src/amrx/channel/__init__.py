"""Channel module for AMRx.

Implements realistic physical communication channel noise models:
1. Additive White Gaussian Noise (AWGN) - thermal noise in receiver frontend.
2. Narrowband Tone Interference - stray carrier, co-channel, or harmonic jammer.
3. Impulse Noise - Bernoulli-Gaussian model for lightning, spark plugs, and switching transients.
4. Mixed Noise - Combined scenario with calibrated power partitioning.

Mathematical Formulation & SNR Convention:
------------------------------------------
In-Band IF SNR Definition:
The receiver frontend has an intermediate frequency (IF) bandpass filter with bandwidth B_if
centered at the carrier frequency f_c.
Only noise that falls INSIDE this bandwidth B_if corrupts the demodulator.

Let P_s = (1/N) * sum s_am^2(t) be the in-band signal power (since s_am is bandlimited to |f - f_c| <= B_audio < B_if/2).
For an in-band target SNR_dB:
    P_noise_if = P_s / (10^(SNR_dB / 10))

For wideband noise with bandwidth f_s / 2, the in-band power fraction is:
    gamma_if = B_if / (f_s / 2) = 2 * B_if / f_s

Total wideband noise variance:
    sigma_wideband^2 = P_noise_if / gamma_if

For Narrowband Tone Interference:
    i(t) = A_i * cos(2 * pi * f_i * t + phi_i)
Where f_i lies within [f_c - B_if/2, f_c + B_if/2].
Since 100% of the tone power lies in-band:
    P_tone_if = A_i^2 / 2 = P_noise_if  ==>  A_i = sqrt(2 * P_noise_if)

For Impulse Noise (Bernoulli-Gaussian):
    i(t) = b(t) * g(t)
Where:
    b(t) ~ Bernoulli(p)  (p is arrival probability per sample)
    g(t) ~ Normal(0, sigma_imp^2)
Average total power = p * sigma_imp^2.
In-band power fraction is gamma_if:
    sigma_imp^2 = P_noise_if / (p * gamma_if)
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


def compute_signal_power(s: np.ndarray) -> float:
    """Compute average power of a signal: P = (1/N) * sum(s^2)."""
    return float(np.mean(s**2))


def add_awgn(
    s_rf: np.ndarray,
    snr_db: float,
    sample_rate_hz: float,
    if_bandwidth_hz: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Add Additive White Gaussian Noise (AWGN) calibrated to in-band IF SNR.

    Parameters
    ----------
    s_rf : np.ndarray
        Clean transmitted RF signal.
    snr_db : float
        Target in-band SNR in dB.
    sample_rate_hz : float
        Simulation sample rate (fs).
    if_bandwidth_hz : float
        Bandwidth of IF passband (B_if).
    rng : np.random.Generator
        NumPy random number generator.

    Returns
    -------
    r_rf : np.ndarray
        Noisy received signal r(t) = s(t) + n(t).
    noise : np.ndarray
        Wideband noise component n(t).
    stats : dict
        Measured noise power, in-band noise power, and actual in-band SNR.
    """
    p_s = compute_signal_power(s_rf)
    gamma_if = min(1.0, (2.0 * if_bandwidth_hz) / sample_rate_hz)
    
    # Target in-band noise power
    snr_linear = 10.0 ** (snr_db / 10.0)
    p_n_if_target = p_s / (snr_linear + 1e-12)
    
    # Total wideband noise variance
    sigma_wideband = np.sqrt(p_n_if_target / gamma_if)
    
    noise = rng.normal(loc=0.0, scale=sigma_wideband, size=len(s_rf))
    r_rf = s_rf + noise

    actual_p_n_total = float(np.mean(noise**2))
    actual_p_n_if = actual_p_n_total * gamma_if
    actual_snr_db = 10.0 * np.log10(p_s / (actual_p_n_if + 1e-12))

    stats = {
        "noise_type": "awgn",
        "target_snr_db": snr_db,
        "actual_in_band_snr_db": float(actual_snr_db),
        "wideband_noise_power": actual_p_n_total,
        "in_band_noise_power": float(actual_p_n_if),
        "sigma_wideband": float(sigma_wideband),
    }
    return r_rf, noise, stats


def add_tone_interference(
    s_rf: np.ndarray,
    t: np.ndarray,
    snr_db: float,
    tone_freq_hz: float,
    rng: np.random.Generator,
    tone_phase_rad: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Add Narrowband Tone Interference calibrated to in-band SNR.

    Parameters
    ----------
    s_rf : np.ndarray
        Clean transmitted RF signal.
    t : np.ndarray
        Time array in seconds.
    snr_db : float
        Target in-band Signal-to-Interference Ratio in dB.
    tone_freq_hz : float
        Frequency of interfering tone in Hz (e.g. fc + 1.5 kHz).
    rng : np.random.Generator
        NumPy random number generator.
    tone_phase_rad : float | None
        Initial phase in radians. If None, chosen randomly in [0, 2*pi).

    Returns
    -------
    r_rf : np.ndarray
        Received signal r(t) = s(t) + i_tone(t).
    interference : np.ndarray
        Tone interference waveform.
    stats : dict
        Measured power and SIR.
    """
    p_s = compute_signal_power(s_rf)
    snr_linear = 10.0 ** (snr_db / 10.0)
    p_tone_target = p_s / (snr_linear + 1e-12)
    
    # A_i = sqrt(2 * P_tone)
    a_i = np.sqrt(2.0 * p_tone_target)
    
    if tone_phase_rad is None:
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
    else:
        phase = tone_phase_rad

    interference = a_i * np.cos(2.0 * np.pi * tone_freq_hz * t + phase)
    r_rf = s_rf + interference

    actual_p_tone = float(np.mean(interference**2))
    actual_snr_db = 10.0 * np.log10(p_s / (actual_p_tone + 1e-12))

    stats = {
        "noise_type": "tone",
        "target_snr_db": snr_db,
        "actual_in_band_snr_db": float(actual_snr_db),
        "tone_freq_hz": tone_freq_hz,
        "tone_amplitude": float(a_i),
        "tone_power": actual_p_tone,
    }
    return r_rf, interference, stats


def add_impulse_noise(
    s_rf: np.ndarray,
    snr_db: float,
    sample_rate_hz: float,
    if_bandwidth_hz: float,
    rng: np.random.Generator,
    prob_impulse: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Add Bernoulli-Gaussian Impulse Noise calibrated to in-band SNR.

    Parameters
    ----------
    s_rf : np.ndarray
        Clean transmitted RF signal.
    snr_db : float
        Target in-band Signal-to-Impulse Ratio in dB.
    sample_rate_hz : float
        Simulation sample rate (fs).
    if_bandwidth_hz : float
        Bandwidth of IF passband (B_if).
    rng : np.random.Generator
        NumPy random number generator.
    prob_impulse : float
        Probability of an impulse occurring at any given sample (default: 0.005 = 0.5%).

    Returns
    -------
    r_rf : np.ndarray
        Received signal r(t) = s(t) + i_imp(t).
    noise : np.ndarray
        Impulse noise waveform.
    stats : dict
        Measured power, sparsity, and actual in-band SNR.
    """
    p_s = compute_signal_power(s_rf)
    gamma_if = min(1.0, (2.0 * if_bandwidth_hz) / sample_rate_hz)
    snr_linear = 10.0 ** (snr_db / 10.0)
    p_n_if_target = p_s / (snr_linear + 1e-12)

    # Average total power P_total = p * sigma_imp^2
    # In-band power = P_total * gamma_if = p * sigma_imp^2 * gamma_if = p_n_if_target
    sigma_imp = np.sqrt(p_n_if_target / (prob_impulse * gamma_if + 1e-12))

    # Bernoulli mask (1 with prob p, 0 with prob 1-p)
    mask = rng.uniform(0.0, 1.0, size=len(s_rf)) < prob_impulse
    # Gaussian amplitudes on the impulses
    impulses = rng.normal(loc=0.0, scale=sigma_imp, size=len(s_rf))
    noise = mask.astype(np.float64) * impulses
    r_rf = s_rf + noise

    actual_p_n_total = float(np.mean(noise**2))
    actual_p_n_if = actual_p_n_total * gamma_if
    actual_snr_db = 10.0 * np.log10(p_s / (actual_p_n_if + 1e-12))
    num_impulses = int(np.sum(mask))

    stats = {
        "noise_type": "impulse",
        "target_snr_db": snr_db,
        "actual_in_band_snr_db": float(actual_snr_db),
        "impulse_probability": prob_impulse,
        "impulse_count": num_impulses,
        "impulse_sigma": float(sigma_imp),
        "in_band_noise_power": float(actual_p_n_if),
    }
    return r_rf, noise, stats


def add_mixed_noise(
    s_rf: np.ndarray,
    t: np.ndarray,
    snr_db: float,
    sample_rate_hz: float,
    if_bandwidth_hz: float,
    tone_freq_hz: float,
    rng: np.random.Generator,
    awgn_fraction: float = 0.50,
    tone_fraction: float = 0.30,
    impulse_fraction: float = 0.20,
    prob_impulse: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Add a calibrated mixture of AWGN, Tone Interference, and Impulse Noise.

    The total in-band noise power P_noise_if is partitioned:
        P_awgn_if   = awgn_fraction * P_noise_if
        P_tone_if   = tone_fraction * P_noise_if
        P_imp_if    = impulse_fraction * P_noise_if
    Such that the total in-band SNR equals target snr_db exactly.
    """
    total_frac = awgn_fraction + tone_fraction + impulse_fraction
    awgn_frac = awgn_fraction / total_frac
    tone_frac = tone_fraction / total_frac
    imp_frac = impulse_fraction / total_frac

    p_s = compute_signal_power(s_rf)
    snr_linear = 10.0 ** (snr_db / 10.0)
    p_noise_if_target = p_s / (snr_linear + 1e-12)
    gamma_if = min(1.0, (2.0 * if_bandwidth_hz) / sample_rate_hz)

    # 1. AWGN component
    sigma_awgn = np.sqrt((awgn_frac * p_noise_if_target) / gamma_if)
    n_awgn = rng.normal(loc=0.0, scale=sigma_awgn, size=len(s_rf))

    # 2. Tone component
    a_tone = np.sqrt(2.0 * tone_frac * p_noise_if_target)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    n_tone = a_tone * np.cos(2.0 * np.pi * tone_freq_hz * t + phase)

    # 3. Impulse component
    sigma_imp = np.sqrt((imp_frac * p_noise_if_target) / (prob_impulse * gamma_if + 1e-12))
    mask = rng.uniform(0.0, 1.0, size=len(s_rf)) < prob_impulse
    n_imp = mask.astype(np.float64) * rng.normal(loc=0.0, scale=sigma_imp, size=len(s_rf))

    # Total combined noise
    noise_total = n_awgn + n_tone + n_imp
    r_rf = s_rf + noise_total

    actual_p_awgn_if = float(np.mean(n_awgn**2)) * gamma_if
    actual_p_tone_if = float(np.mean(n_tone**2))
    actual_p_imp_if = float(np.mean(n_imp**2)) * gamma_if
    actual_p_total_if = actual_p_awgn_if + actual_p_tone_if + actual_p_imp_if
    actual_snr_db = 10.0 * np.log10(p_s / (actual_p_total_if + 1e-12))

    stats = {
        "noise_type": "mixed",
        "target_snr_db": snr_db,
        "actual_in_band_snr_db": float(actual_snr_db),
        "awgn_power_fraction": awgn_frac,
        "tone_power_fraction": tone_frac,
        "impulse_power_fraction": imp_frac,
        "in_band_noise_power": actual_p_total_if,
    }
    return r_rf, noise_total, stats


def simulate_channel(
    s_rf: np.ndarray,
    t: np.ndarray,
    noise_type: str,
    snr_db: float,
    sample_rate_hz: float,
    carrier_freq_hz: float,
    if_bandwidth_hz: float,
    seed: int = 42,
    tone_offset_hz: float = 1500.0,
    prob_impulse: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Master channel simulator routing to configured noise scenario.

    Parameters
    ----------
    s_rf : np.ndarray
        Clean transmitted RF signal.
    t : np.ndarray
        Time array in seconds.
    noise_type : str
        One of 'clean', 'awgn', 'tone', 'impulse', 'mixed'.
    snr_db : float
        Target in-band SNR in dB.
    sample_rate_hz : float
        Simulation rate fs.
    carrier_freq_hz : float
        Carrier frequency fc.
    if_bandwidth_hz : float
        IF passband bandwidth B_if.
    seed : int
        RNG seed for reproducibility.
    tone_offset_hz : float
        Offset from fc for tone interference (e.g. +1500 Hz).
    prob_impulse : float
        Probability of an impulse per sample.

    Returns
    -------
    r_rf : np.ndarray
        Noisy RF waveform at receiver antenna.
    noise : np.ndarray
        Noise/interference waveform alone.
    stats : dict
        Channel statistics and measured in-band SNR.
    """
    rng = np.random.default_rng(seed)

    if noise_type == "clean":
        noise = np.zeros_like(s_rf)
        stats = {
            "noise_type": "clean",
            "target_snr_db": float("inf"),
            "actual_in_band_snr_db": float("inf"),
            "in_band_noise_power": 0.0,
        }
        return s_rf.copy(), noise, stats

    elif noise_type == "awgn":
        return add_awgn(s_rf, snr_db, sample_rate_hz, if_bandwidth_hz, rng)

    elif noise_type == "tone":
        f_tone = carrier_freq_hz + tone_offset_hz
        return add_tone_interference(s_rf, t, snr_db, f_tone, rng)

    elif noise_type == "impulse":
        return add_impulse_noise(s_rf, snr_db, sample_rate_hz, if_bandwidth_hz, rng, prob_impulse)

    elif noise_type == "mixed":
        f_tone = carrier_freq_hz + tone_offset_hz
        return add_mixed_noise(
            s_rf, t, snr_db, sample_rate_hz, if_bandwidth_hz, f_tone, rng, prob_impulse=prob_impulse
        )

    else:
        raise ValueError(
            f"Unsupported noise_type '{noise_type}'. Must be one of: 'clean', 'awgn', 'tone', 'impulse', 'mixed'."
        )
