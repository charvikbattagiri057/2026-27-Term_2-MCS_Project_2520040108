"""Audio I/O utilities for AMRx Streamlit Dashboard.

Safely handles audio playback and WAV file serialization with lazy sounddevice import
(gracefully handling environments where PortAudio C-libraries are missing).
"""

import io
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from scipy.io import wavfile


def save_audio_to_bytes(
    audio_data: np.ndarray,
    sample_rate_hz: int = 8000,
) -> bytes:
    """Encode floating-point audio [-1.0, 1.0] to in-memory 16-bit PCM WAV bytes."""
    x = np.asarray(audio_data, dtype=np.float64).flatten()
    max_val = np.max(np.abs(x))
    if max_val > 1.0:
        x = x / max_val

    # Convert to 16-bit integer PCM
    pcm16 = (x * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    wavfile.write(buffer, int(sample_rate_hz), pcm16)
    return buffer.getvalue()


def play_audio_sounddevice(
    audio_data: np.ndarray,
    sample_rate_hz: int = 8000,
) -> Tuple[bool, str]:
    """Attempt live audio playback using sounddevice with lazy import."""
    try:
        import sounddevice as sd
        sd.play(audio_data, samplerate=int(sample_rate_hz))
        return True, "Playing audio through system output device..."
    except ImportError:
        return False, "sounddevice package is not installed."
    except Exception as e:
        return False, f"Audio device error (PortAudio may be missing): {e}"
