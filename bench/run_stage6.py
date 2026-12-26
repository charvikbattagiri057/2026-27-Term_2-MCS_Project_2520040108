"""Stage 6 Benchmark: Intelligent Policy Router & Reasoning Trace Verification.

Validates:
1. Explainable Reasoning Trace generation (logged to results/stage6_reasoning_trace.jsonl).
2. Comparison of the AI Router against:
   - Fixed IF Baseline Receiver (no adaptive cancellation)
   - Fixed RLS Tone Canceller (always active)
   - Fixed RF Impulse Blanker (always active)
   - Oracle Router (perfect ground-truth knowledge)
3. Quantitative SI-SNR gain achieved across all 4 noise environments.

Outputs:
- JSONL Trace: results/stage6_reasoning_trace.jsonl
- Plot: results/stage6_router_benchmark.png
"""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

from amrx import load_config
from amrx.adaptive import impulse_blanker, run_adaptive_notch_canceller
from amrx.channel import simulate_channel
from amrx.metrics import compute_audio_metrics
from amrx.noise_id import RandomForestNoiseClassifier
from amrx.router import AdaptiveRouter
from amrx.rx import demodulate_am_envelope
from amrx.signals import generate_message
from amrx.tx import modulate_am


def run_stage6_demo(
    save_plot: bool = True,
    output_plot_path: str | Path = "results/stage6_router_benchmark.png",
    trace_path: str | Path = "results/stage6_reasoning_trace.jsonl",
    model_path: str | Path = "results/noise_classifier.npz",
) -> dict:
    """Execute Stage 6 benchmark, log reasoning trace, and generate comparison plot."""
    print("=" * 80)
    print("STAGE 6: INTELLIGENT POLICY ROUTER & REASONING TRACE BENCHMARK")
    print("=" * 80)

    cfg = load_config()
    fs = float(cfg["system"]["sample_rate_hz"])
    fs_audio = float(cfg["system"]["audio_rate_hz"])
    fc = float(cfg["system"]["carrier_freq_hz"])
    seed = int(cfg["system"]["seed"])
    if_bw = float(cfg["channel"]["if_bandwidth_hz"])
    m_idx = float(cfg["transmitter"]["modulation_index"])
    a_c = float(cfg["transmitter"]["carrier_amplitude"])
    duration = 0.06

    # Load trained model data
    model_file = Path(model_path)
    if not model_file.exists():
        # Train on the fly if not yet saved
        from bench.run_stage5 import run_stage5_demo
        run_stage5_demo(save_plot=False)

    data = np.load(model_file)
    X_train, y_train = data["X_train"], data["y_train"]
    rf = RandomForestNoiseClassifier(n_estimators=30, max_depth=6, seed=42)
    rf.fit(X_train, y_train)

    router = AdaptiveRouter(
        classifier=rf,
        fs=fs,
        fs_audio=fs_audio,
        fc=fc,
        if_bandwidth_hz=if_bw,
        confidence_threshold=0.60,
        trace_log_path=trace_path,
    )

    # Clean signal reference
    t_rf, m_rf = generate_message(duration, fs, "multitone", seed=seed)
    t_aud, m_aud = generate_message(duration, fs_audio, "multitone", seed=seed)
    s_am, _, _ = modulate_am(t_rf, m_rf, fc, m_idx, a_c)

    _, m_aud_ref = demodulate_am_envelope(
        s_am, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
    )

    test_scenarios = [
        {"name": "AWGN (15 dB)", "type": "awgn", "snr": 15.0, "tone_offset": 1500.0, "p_imp": 0.005},
        {"name": "Tone (10 dB)", "type": "tone", "snr": 10.0, "tone_offset": 1500.0, "p_imp": 0.005},
        {"name": "Impulse (8 dB)", "type": "impulse", "snr": 8.0, "tone_offset": 1500.0, "p_imp": 0.005},
        {"name": "Mixed (10 dB)", "type": "mixed", "snr": 10.0, "tone_offset": 1500.0, "p_imp": 0.005},
    ]

    results = []
    print(f"{'Scenario':<16} | {'Fixed IF':<10} | {'Fixed RLS':<10} | {'Fixed Blanker':<14} | {'AI Router':<11} | {'Oracle':<10}")
    print("-" * 80)

    for frame_id, scen in enumerate(test_scenarios):
        # Generate noisy channel frame
        r_rf, _, stats = simulate_channel(
            s_rf=s_am,
            t=t_rf,
            noise_type=scen["type"],
            snr_db=scen["snr"],
            sample_rate_hz=fs,
            carrier_freq_hz=fc,
            if_bandwidth_hz=if_bw,
            seed=seed + frame_id * 10,
            tone_offset_hz=scen["tone_offset"],
            prob_impulse=scen["p_imp"],
        )

        min_len = min(len(m_aud_ref), int(len(r_rf) * (fs_audio / fs)))
        trim = max(4, int(0.04 * min_len))

        # 1. Fixed IF Baseline
        _, m_fixed_if = demodulate_am_envelope(
            r_rf, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
        )
        snr_fixed_if = compute_audio_metrics(m_aud_ref[trim:-trim], m_fixed_if[trim:-trim])["si_snr_db"]

        # 2. Fixed RLS Canceller (Always on)
        t_aud_eval = np.arange(min_len) / fs_audio
        m_fixed_rls, _, _ = run_adaptive_notch_canceller(
            m_fixed_if[:min_len], t_aud_eval, tone_freq_hz=scen["tone_offset"], method="rls"
        )
        snr_fixed_rls = compute_audio_metrics(m_aud_ref[trim:-trim], m_fixed_rls[trim:-trim])["si_snr_db"]

        # 3. Fixed RF Impulse Blanker (Always on)
        r_blanked, _, _ = impulse_blanker(r_rf, threshold_sigma=3.0, margin_samples=5)
        _, m_fixed_blank = demodulate_am_envelope(
            r_blanked, fs, fs_audio, dc_blocking=True, use_if_filter=True, carrier_freq_hz=fc, if_bandwidth_hz=if_bw
        )
        snr_fixed_blank = compute_audio_metrics(m_aud_ref[trim:-trim], m_fixed_blank[trim:-trim])["si_snr_db"]

        # 4. Intelligent Policy Router (Ours)
        m_router, trace = router.route_and_process(r_rf, frame_id=frame_id, ground_truth_class=scen["type"])
        snr_router = compute_audio_metrics(m_aud_ref[trim:-trim], m_router[trim:-trim])["si_snr_db"]

        # 5. Oracle Router (Selects optimal pipeline knowing ground truth)
        if scen["type"] == "tone":
            m_oracle = m_fixed_rls
        elif scen["type"] == "impulse":
            m_oracle = m_fixed_blank
        elif scen["type"] == "mixed":
            m_oracle, _, _ = run_adaptive_notch_canceller(
                m_fixed_blank[:min_len], t_aud_eval, tone_freq_hz=scen["tone_offset"], method="rls"
            )
        else:  # awgn / clean
            m_oracle = m_fixed_if
        snr_oracle = compute_audio_metrics(m_aud_ref[trim:-trim], m_oracle[trim:-trim])["si_snr_db"]

        row = {
            "scenario": scen["name"],
            "type": scen["type"],
            "fixed_if": snr_fixed_if,
            "fixed_rls": snr_fixed_rls,
            "fixed_blanker": snr_fixed_blank,
            "ai_router": snr_router,
            "oracle": snr_oracle,
            "chosen_path": trace["chosen_path"],
            "reason": trace["reason"],
            "confidence": trace["confidence"],
        }
        results.append(row)

        print(
            f"{scen['name']:<16} | {snr_fixed_if:>8.2f}dB | {snr_fixed_rls:>8.2f}dB | "
            f"{snr_fixed_blank:>12.2f}dB | {snr_router:>9.2f}dB | {snr_oracle:>8.2f}dB"
        )

    print("=" * 80)
    print("\nSAMPLE REASONING TRACE LOG ENTRY:")
    with open(trace_path, "r", encoding="utf-8") as f:
        first_line = json.loads(f.readline())
        print(json.dumps(first_line, indent=2))
    print(f"\nFull trace logged to: {Path(trace_path).resolve()}")

    if save_plot:
        plot_file = Path(output_plot_path)
        plot_file.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 6))
        scen_labels = [r["scenario"] for r in results]
        x = np.arange(len(scen_labels))
        width = 0.17

        rects1 = ax.bar(x - 2*width, [r["fixed_if"] for r in results], width, label="Fixed IF Baseline", color="#95a5a6")
        rects2 = ax.bar(x - 1*width, [r["fixed_rls"] for r in results], width, label="Fixed RLS Canceller", color="#e67e22")
        rects3 = ax.bar(x, [r["fixed_blanker"] for r in results], width, label="Fixed RF Blanker", color="#3498db")
        rects4 = ax.bar(x + 1*width, [r["ai_router"] for r in results], width, label="AI Policy Router (Ours)", color="#2ecc71", edgecolor="black", linewidth=1.5)
        rects5 = ax.bar(x + 2*width, [r["oracle"] for r in results], width, label="Oracle Router", color="#9b59b6", alpha=0.7)

        ax.set_ylabel("Demodulated Audio SI-SNR (dB)", fontsize=11, fontweight="bold")
        ax.set_title("AMRx Stage 6: AI Policy Router vs Fixed Pipelines & Oracle", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scen_labels, fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5, axis="y")

        fig.savefig(plot_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Benchmark comparison plot saved to: {plot_file.resolve()}")

    return results


if __name__ == "__main__":
    run_stage6_demo()
