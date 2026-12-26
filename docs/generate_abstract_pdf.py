"""Generate a formal, single-page Academic Abstract PDF for MCS Project 16."""

from pathlib import Path
import subprocess

DOCS_DIR = Path(r"D:\Charvik 2-2\MCS\AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation\docs")
HTML_FILE = DOCS_DIR / "abstract.html"
PDF_FILE = DOCS_DIR / "Project_16_Abstract.pdf"

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Project 16 Abstract - AI-Based Adaptive AM Receiver</title>
<style>
    @page {
        size: A4;
        margin: 22mm 20mm 22mm 20mm;
    }
    body {
        font-family: 'Times New Roman', Times, serif;
        font-size: 11.5pt;
        line-height: 1.55;
        color: #111;
        margin: 0;
        padding: 0;
    }
    .header-tag {
        text-align: center;
        font-size: 10pt;
        text-transform: uppercase;
        letter-spacing: 0.8pt;
        color: #444;
        margin-bottom: 6pt;
    }
    h1.title {
        font-size: 17pt;
        font-weight: bold;
        text-align: center;
        margin: 0 0 10pt 0;
        line-height: 1.3;
    }
    .team-block {
        text-align: center;
        font-size: 10.5pt;
        margin-bottom: 6pt;
        line-height: 1.45;
    }
    .affil {
        text-align: center;
        font-size: 10pt;
        color: #333;
        margin-bottom: 16pt;
        line-height: 1.4;
        border-bottom: 1pt solid #222;
        padding-bottom: 10pt;
    }
    h2.abstract-heading {
        font-size: 13pt;
        font-weight: bold;
        text-transform: uppercase;
        text-align: center;
        letter-spacing: 1pt;
        margin: 12pt 0 10pt 0;
    }
    p {
        text-align: justify;
        margin: 0 0 10pt 0;
        text-indent: 18pt;
    }
    p.no-indent {
        text-indent: 0;
    }
    .highlights {
        margin: 12pt 0;
        padding: 10pt 14pt;
        background: #f8f9fa;
        border-left: 3pt solid #1a365d;
        font-size: 10.5pt;
    }
    .highlights ul {
        margin: 4pt 0 0 0;
        padding-left: 16pt;
    }
    .highlights li {
        margin-bottom: 4pt;
        text-align: justify;
    }
    .keywords {
        margin-top: 14pt;
        padding-top: 8pt;
        border-top: 0.5pt solid #888;
        font-size: 10.5pt;
        text-align: justify;
    }
</style>
</head>
<body>

<div class="header-tag">Modern Communication Systems (25EC2205E) &bull; Project 16 Abstract</div>

<h1 class="title">AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation</h1>

<div class="team-block">
    <b>B. Ranga Charvik</b> (2520040108) &nbsp;&bull;&nbsp;
    <b>R. Gnaneshwar</b> (2520040076)<br>
    <b>P. Kethan</b> (2520040033) &nbsp;&bull;&nbsp;
    <b>H. Hemanth</b> (2520040036)
</div>

<div class="affil">
    Department of Electronics and Communication Engineering<br>
    KLH University, Hyderabad, Telangana, India &bull; Academic Year 2026&ndash;2027
</div>

<h2 class="abstract-heading">Abstract</h2>

<p>Amplitude Modulation (AM), particularly Double-Sideband Large Carrier (DSB-LC), remains widely used in aeronautical VHF voice links, maritime safety broadcasting, and long-range emergency communications owing to its simplicity and passive envelope recovery capability. However, conventional fixed superheterodyne AM receivers rely on static intermediate frequency (IF) bandpass filtering and envelope detection, making them highly vulnerable to non-stationary radio-frequency impairments such as broadband thermal additive white Gaussian noise (AWGN), narrowband continuous-wave (CW) tone jamming, impulsive ignition/switchgear sparks, and composite multi-source interference. Conversely, applying a single adaptive filter or deep neural network indiscriminately to every received signal introduces severe misadjustment loss, phase distortion, and unnecessary computational overhead during clean or high-SNR reception.</p>

<p>To overcome these limitations, this project presents a cognitive, AI-based adaptive AM receiver that autonomously senses incoming passband conditions, classifies the dominant channel impairment, and dynamically routes each signal frame to its mathematically optimal noise cancellation engine without requiring an external reference microphone. A complete end-to-end Python simulation pipeline is implemented, synthesizing baseband speech-like and multi-tone audio at 8 kHz, upsampling to a 400 kHz RF simulation rate, modulating onto a 50 kHz DSB-LC carrier (modulation index <i>m</i> = 0.7), and injecting calibrated in-band IF noise across 5&ndash;25 dB SNR. On the receiver side, six physical DSP and statistical features&mdash;excess kurtosis, crest factor, spectral flatness (Wiener entropy), narrowband peak ratio, a DSB-LC sideband asymmetry metric that isolates unsynchronized tone jammers from symmetric message sidebands, and non-data-aided SNR&mdash;are extracted per frame and classified by a <i>scikit-learn</i> Random Forest model achieving 100.0% test accuracy across five channel states (<i>clean</i>, <i>awgn</i>, <i>tone</i>, <i>impulse</i>, and <i>mixed</i>).</p>

<p>Based on the classifier output, confidence score, and real-time M<sub>2</sub>M<sub>4</sub> moment SNR estimation, an explainable policy router selects one of four specialized processing paths and logs a human-readable JSON reasoning trace: (1) an RF antenna-stage Median Absolute Deviation (MAD) impulse blanker that excises spark transients prior to IF bandpass filtering to prevent filter ringing; (2) a dual-tap quadrature adaptive notch filter (NLMS/RLS) tuned dynamically for narrowband tone cancellation; (3) a lightweight CPU-friendly PyTorch 1D-CNN autoencoder (~63k parameters) for non-linear manifold denoising under heavy thermal AWGN (&le;12 dB SNR); or (4) an optimal linear 4th-order Butterworth IF bypass that guarantees zero misadjustment loss on clean and moderate-SNR channels.</p>

<div class="highlights">
    <b>Key Verified Outcomes (Scale-Invariant SNR):</b>
    <ul>
        <li><b>Narrowband Tone Interference:</b> +9.33 dB mean SI-SNR gain across 5&ndash;25 dB sweeps (and +21.32 dB gain on 5-second speech-like audio at 10 dB SNR).</li>
        <li><b>Impulsive Spark Noise:</b> +3.50 dB mean SI-SNR gain across sweeps (+9.97 dB gain at 5 dB SNR via pre-IF RF blanking).</li>
        <li><b>Broadband AWGN &amp; Mixed Impairments:</b> +1.34 dB mean gain on AWGN and +1.48 dB mean gain on mixed interference (+3.56 dB on 5-second speech-like mixed audio).</li>
        <li><b>Interactive Deployment:</b> Includes an interactive Streamlit web dashboard with live channel controls, AI reasoning trace inspection, FFT/waveform plots, and in-memory WAV audio playback.</li>
    </ul>
</div>

<div class="keywords">
    <b>Keywords:</b> Cognitive Radio, Adaptive AM Receiver, Intelligent Noise Cancellation, Random Forest Classification, Normalized LMS (NLMS), Recursive Least Squares (RLS), 1D-CNN Autoencoder, Sideband Asymmetry Theorem, Scale-Invariant SNR (SI-SNR).
</div>

</body>
</html>
"""

DOCS_DIR.mkdir(parents=True, exist_ok=True)
HTML_FILE.write_text(html_content, encoding="utf-8")

chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
cmd = [
    chrome_exe,
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--print-to-pdf-no-header",
    f"--print-to-pdf={PDF_FILE}",
    str(HTML_FILE),
]
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)
if PDF_FILE.exists():
    print(f"PDF generated: {PDF_FILE} ({PDF_FILE.stat().st_size:,} bytes)")
