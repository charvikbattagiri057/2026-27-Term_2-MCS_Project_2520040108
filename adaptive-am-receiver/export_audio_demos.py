"""Export ready-to-play 2.0-second WAV demo files to outputs/audio_demos/
for offline playback during faculty demonstrations.

Project 16: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation
KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

from pathlib import Path

from denoiser import load_denoiser
from router import SmartRouter, load_classifier
from signal_sim import (
    AUDIO_SAMPLE_RATE,
    CARRIER_FREQ,
    DEFAULT_SEED,
    IF_BANDWIDTH,
    RF_SAMPLE_RATE,
    audio_to_wav_bytes,
    compute_si_snr,
    demodulate_am,
    generate_message,
    inject_noise,
    modulate_am,
    resample_to_rf,
)

OUTPUT_AUDIO_DIR = Path(__file__).resolve().parent / "outputs" / "audio_demos"


def export_demos(duration_sec: float = 5.0, seed: int = DEFAULT_SEED) -> None:
    OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    router = SmartRouter(classifier=load_classifier(), denoiser=load_denoiser(), confidence_threshold=0.50)

    _, m_aud = generate_message(duration_sec, AUDIO_SAMPLE_RATE, "speech_like", seed=seed)
    t_rf, m_rf = resample_to_rf(m_aud, AUDIO_SAMPLE_RATE, RF_SAMPLE_RATE)
    s_rf = modulate_am(t_rf, m_rf, CARRIER_FREQ)
    _, clean_demod = demodulate_am(s_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)

    (OUTPUT_AUDIO_DIR / "01_clean_reference.wav").write_bytes(audio_to_wav_bytes(clean_demod, AUDIO_SAMPLE_RATE))

    scenarios = [
        ("tone", 10.0, "02_tone_noisy.wav", "03_tone_ai_cleaned.wav"),
        ("impulse", 5.0, "04_impulse_noisy.wav", "05_impulse_ai_cleaned.wav"),
        ("awgn", 5.0, "06_awgn_noisy.wav", "07_awgn_ai_cleaned.wav"),
        ("mixed", 8.0, "08_mixed_noisy.wav", "09_mixed_ai_cleaned.wav"),
    ]

    steady = int(0.02 * AUDIO_SAMPLE_RATE)
    for n_type, snr, noisy_name, clean_name in scenarios:
        r_rf, _ = inject_noise(
            s_rf, t_rf, noise_type=n_type, snr_db=snr,
            tone_offset_hz=1500.0, impulse_prob=0.005, seed=seed
        )
        res = router.process_frame(r_rf, frame_idx=0)
        noisy_aud = res["baseline_audio"]
        ai_aud = res["cleaned_audio"]

        (OUTPUT_AUDIO_DIR / noisy_name).write_bytes(audio_to_wav_bytes(noisy_aud, AUDIO_SAMPLE_RATE))
        (OUTPUT_AUDIO_DIR / clean_name).write_bytes(audio_to_wav_bytes(ai_aud, AUDIO_SAMPLE_RATE))

        s_base = compute_si_snr(clean_demod[steady:], noisy_aud[steady:])
        s_ai = compute_si_snr(clean_demod[steady:], ai_aud[steady:])
        print(
            f"{n_type.upper():8s} ({snr:4.1f} dB) | Path: {res['decision']['chosen_path']:18s} | "
            f"Fixed={s_base:6.2f} dB -> AI={s_ai:6.2f} dB (Gain {s_ai - s_base:+6.2f} dB)"
        )

    print(f"\nSaved 9 WAV files to: {OUTPUT_AUDIO_DIR}")


if __name__ == "__main__":
    export_demos()
