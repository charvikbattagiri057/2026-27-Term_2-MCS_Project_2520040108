"""Router and Reasoning Trace Module for AMRx.

Implements the explainable decision policy that maps noise class, confidence,
and SNR estimates to the optimal cleanup method (LMS, RLS, Impulse Blanking,
Neural Suppressor, or Bypass).

Outputs an explainable JSON-Lines (JSONL) Reasoning Trace for every frame.
"""

from pathlib import Path
import json
from typing import Dict, Any, Tuple, Optional
import numpy as np


class RouterPolicy:
    """Intelligent Routing Policy for Noise Cancellation."""

    def __init__(self, confidence_threshold: float = 0.50):
        self.confidence_threshold = confidence_threshold

    def decide(
        self,
        prediction: Dict[str, Any],
        frame_idx: int = 0,
        timestamp_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Make an explainable routing decision from classification features.

        Parameters
        ----------
        prediction : dict
            Output from NoiseClassifier.predict(): contains predicted_class,
            confidence, and extracted features.
        frame_idx : int
            Sequential frame index.
        timestamp_sec : float
            Current time in simulation.

        Returns
        -------
        decision : dict
            Selected path, tuned parameters, and human-readable reasoning trace.
        """
        pred_class = prediction["predicted_class"]
        conf = float(prediction["confidence"])
        feats = prediction["features"]
        kurt = float(feats.get("kurtosis", 3.0))
        npr = float(feats.get("narrowband_peak_ratio", 1.0))
        sf = float(feats.get("spectral_flatness", 0.5))
        snr_est = float(feats.get("snr_estimate_db", 15.0))
        peak_f = float(feats.get("peak_freq_hz", 0.0))

        # Decision Logic: Clean / Bypass check
        if pred_class == "clean" or (conf < self.confidence_threshold and snr_est > 25.0):
            chosen_path = "bypass"
            reason = (
                f"Signal is clean or noise level is negligible (conf={conf:.1%}, "
                f"estimated SNR={snr_est:.1f} dB). Bypassing adaptive cancellation to avoid misadjustment loss."
            )
            params = {}

        elif pred_class == "tone":
            # Narrowband Tone detected
            chosen_path = "rls_canceller" if snr_est < 15.0 else "nlms_canceller"
            params = {
                "tone_freq_hz": max(300.0, min(3800.0, peak_f if peak_f > 100.0 else 1500.0)),
                "step_size": 0.06,
                "forgetting_factor": 0.992,
            }
            reason = (
                f"Narrowband tone interference detected (conf={conf:.1%}, NPR={npr:.1f}) at ~{params['tone_freq_hz']:.0f} Hz. "
                f"Routing to {chosen_path.upper()} for adaptive carrier/sideband notch cancellation."
            )

        elif pred_class == "impulse":
            chosen_path = "rf_impulse_blanker"
            sigma_thresh = 3.2 if kurt > 12.0 else 2.8
            params = {"threshold_sigma": sigma_thresh, "margin_samples": 5}
            reason = (
                f"Excess kurtosis ({kurt:.1f} >> 3.0) and high crest factor indicate impulsive spark transients. "
                f"Routing to RF antenna-stage MAD impulse blanker (threshold={sigma_thresh:.1f}σ) to prevent filter ringing."
            )

        elif pred_class == "mixed":
            chosen_path = "hybrid_cascade"
            params = {
                "rf_blanking_sigma": 3.0,
                "tone_freq_hz": max(300.0, min(3800.0, peak_f if peak_f > 100.0 else 1500.0)),
                "use_neural": True,
            }
            reason = (
                f"Mixed impairment detected (kurtosis={kurt:.1f}, NPR={npr:.1f}, SFM={sf:.2f}). "
                f"Routing to cascaded RF blanker + adaptive tone canceller + neural post-filter."
            )

        elif pred_class == "awgn":
            if snr_est <= 12.0:
                chosen_path = "neural_suppressor"
                params = {"model": "conv1d_autoencoder"}
                reason = (
                    f"High-power thermal noise detected (SFM={sf:.2f}, SNR={snr_est:.1f} dB <= 12 dB). "
                    f"Routing to 1-D ConvNet Neural Suppressor for non-linear manifold denoising."
                )
            else:
                chosen_path = "if_filter_optimal"
                params = {"bandwidth_hz": 16000.0}
                reason = (
                    f"Moderate broadband thermal noise (SNR={snr_est:.1f} dB). "
                    f"Routing to 4th-order IF bandpass filter; linear filtering is optimal above 12 dB."
                )

        else:
            chosen_path = "bypass"
            reason = "Default fallback to direct receiver path."
            params = {}

        trace_entry = {
            "frame_idx": frame_idx,
            "timestamp_sec": round(timestamp_sec, 4),
            "predicted_class": pred_class,
            "confidence": round(conf, 4),
            "estimated_snr_db": round(snr_est, 2),
            "chosen_path": chosen_path,
            "parameters": params,
            "reason": reason,
            "features": {k: round(v, 4) for k, v in feats.items() if k != "peak_freq_hz"},
        }

        return trace_entry


class ReasoningTraceLogger:
    """Logs explainable JSON-Lines reasoning traces to disk."""

    def __init__(self, log_path: str | Path = "results/reasoning_trace.jsonl"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Clear previous run
        with open(self.log_path, "w", encoding="utf-8") as f:
            pass

    def log(self, trace_entry: Dict[str, Any]):
        """Append one JSON line to the trace log."""
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace_entry) + "\n")

    def read_all(self) -> list[dict]:
        """Read all logged trace entries."""
        if not self.log_path.exists():
            return []
        entries = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))
        return entries
