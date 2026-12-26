"""Generate a formal PDF for the 35-Paper Literature Survey."""

from pathlib import Path
import subprocess

DOCS_DIR = Path(r"D:\Charvik 2-2\MCS\AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation\docs")
HTML_FILE = DOCS_DIR / "literature_survey.html"
PDF_FILE = DOCS_DIR / "Project_16_Literature_Survey.pdf"

sections = [
    ("1. AM Communication Systems & Conventional Receiver Limitations", [
        ("[1]", "J. G. Proakis & M. Salehi (2002)", "Communication Systems Engineering (2nd ed.)", "Formalizes DSB-LC AM modulation, carrier power efficiency, and superheterodyne IF filtering; assumes stationary AWGN channels."),
        ("[2]", "B. P. Lathi & Z. Ding (2009)", "Modern Digital and Analog Communication Systems (4th ed.)", "Derives Hilbert-transform analytic envelope detection and synchronous demodulation; shows envelope detectors suffer threshold degradation below 10 dB SNR."),
        ("[3]", "S. O. Rice (1944)", "Mathematical analysis of random noise (Bell Syst. Tech. J.)", "Establishes foundational Gaussian noise statistics in linear and non-linear communication receivers."),
        ("[4]", "S. O. Rice (1948)", "Statistical properties of a sine wave plus random noise (Bell Syst. Tech. J.)", "Analyzes envelope statistics of carrier + noise, proving non-linear intermodulation distortion when noise approaches carrier amplitude."),
        ("[5]", "A. V. Oppenheim & R. W. Schafer (2009)", "Discrete-Time Signal Processing (3rd ed.)", "Establishes multirate decimation, anti-aliasing Butterworth filtering, and polyphase resampling in digital IF-to-baseband receivers."),
    ]),
    ("2. Channel Noise & Interference Modeling", [
        ("[6]", "H. Nyquist (1928)", "Thermal agitation of electric charge in conductors (Phys. Rev.)", "Establishes broadband thermal AWGN power spectral density limits in RF front-end amplifiers."),
        ("[7]", "D. Middleton (1977)", "Statistical-physical models of electromagnetic interference (IEEE Trans. EMC)", "Introduces Class A/B non-Gaussian impulsive EMI models for man-made spark and ignition interference."),
        ("[8]", "K. L. Blackard, T. S. Rappaport & C. W. Bostian (1993)", "Measurements and models of RF impulsive noise (IEEE JSAC)", "Empirically characterizes impulsive spark arrivals and high peak-to-RMS behavior in wireless channels."),
        ("[9]", "M. Ghosh (1996)", "Effect of impulse noise on multicarrier and single-carrier systems (IEEE Trans. Commun.)", "Demonstrates that narrowband IF filters smear sharp RF impulses into long-duration ringing bursts."),
        ("[10]", "F. Harris (1978)", "On the use of windows for harmonic analysis with the DFT (Proc. IEEE)", "Establishes Hann-windowed spectral leakage suppression for accurate narrowband tone detection."),
    ]),
    ("3. Classical Adaptive Filtering: LMS, NLMS, RLS & Notch", [
        ("[11]", "B. Widrow et al. (1975)", "Adaptive noise cancelling: Principles and applications (Proc. IEEE)", "Introduces LMS adaptive noise cancellation and adaptive line enhancers; requires a correlated reference or decorrelation delay."),
        ("[12]", "B. Widrow & S. D. Stearns (1985)", "Adaptive Signal Processing", "Derives LMS convergence bounds and misadjustment loss showing excess MSE in clean/stationary channels."),
        ("[13]", "S. Haykin (2013)", "Adaptive Filter Theory (5th ed.)", "Unified mathematical treatment of NLMS O(M) and RLS O(M^2) Riccati recursion, highlighting convergence vs. complexity tradeoffs."),
        ("[14]", "A. H. Sayed (2003)", "Fundamentals of Adaptive Filtering", "Proves numerical stability conditions for RLS covariance matrix updates and forgetting factor tracking."),
        ("[15]", "J. R. Treichler, C. R. Johnson & M. G. Larimore (2001)", "Theory and Design of Adaptive Filters", "Details adaptive notch filter structures for sinusoidal jammer excision without distorting broadband speech."),
        ("[16]", "P. S. R. Diniz (2013)", "Adaptive Filtering: Algorithms and Practical Implementation", "Compares step-size normalization in NLMS against variable-forgetting-factor RLS in non-stationary channels."),
        ("[17]", "V. J. Mathews (1991)", "Adaptive polynomial filters (IEEE Signal Process. Mag.)", "Shows linear adaptive filters fail on non-linear/impulsive distortions and diverge under heavy-tailed spikes."),
    ]),
    ("4. Impulse Noise Blanking & Robust Statistics", [
        ("[18]", "P. J. Huber (1981)", "Robust Statistics", "Establishes outlier-resistant scale estimation, motivating median-based detectors over sample variance."),
        ("[19]", "F. R. Hampel (1974)", "The influence curve and its role in robust estimation (JASA)", "Formalizes Median Absolute Deviation (MAD) and the 1.4826 Gaussian consistency factor used in spike thresholding."),
        ("[20]", "S. V. Zhidkov (2008)", "Analysis and comparison of simple impulsive noise mitigation schemes (IEEE Trans. Commun.)", "Compares clipping and blanking nonlinearities, proving pre-filter blanking preserves receiver SNR."),
        ("[21]", "J. Meng et al. (2012)", "Sparse recovery for impulse noise mitigation in receivers (IEEE Trans. Signal Process.)", "Demonstrates that excising impulses in time domain prior to bandpass filtering prevents energy smearing."),
    ]),
    ("5. Cognitive Radio, Spectrum Sensing & ML Classification", [
        ("[22]", "J. Mitola & G. Q. Maguire (1999)", "Cognitive radio: Making software radios more personal (IEEE Pers. Commun.)", "Coins the Cognitive Radio paradigm: radios that sense their RF environment and adaptively reconfigure signal chains."),
        ("[23]", "S. Haykin (2005)", "Cognitive radio: Brain-empowered wireless communications (IEEE JSAC)", "Defines the cognitive cycle (sense -> analyze -> decide -> act) for dynamic interference mitigation."),
        ("[24]", "A. Sahai & D. Cabric (2005)", "A tutorial on spectrum sensing: Misconceptions and challenges (IEEE DySPAN)", "Exposes SNR walls in energy detectors under noise uncertainty, motivating multi-feature statistical sensing."),
        ("[25]", "L. Breiman (2001)", "Random forests (Machine Learning)", "Introduces bagged decision-tree ensembles with random feature subspacing, providing high accuracy and interpretability on tabular DSP features."),
        ("[26]", "T. J. O'Shea, J. Corgan & T. C. Clancy (2016)", "Convolutional radio modulation recognition networks (EANN)", "Applies ML/DL to raw RF modulation and channel recognition; black-box CNNs lack explainable routing traces."),
        ("[27]", "S. Rajendran et al. (2018)", "Distributed deep learning for spectrum sensing (IEEE Trans. Wireless Commun.)", "Demonstrates spectral-feature-driven ML classification across diverse SNR regimes in wireless receivers."),
    ]),
    ("6. Non-Data-Aided SNR Estimation", [
        ("[28]", "D. R. Pauluzzi & N. C. Beaulieu (2000)", "Comparison of SNR estimation techniques for AWGN (IEEE Trans. Commun.)", "Benchmarks the blind M2M4 moment SNR estimator, proving accurate online SNR tracking without pilot symbols."),
        ("[29]", "R. Matzke (2001)", "Moment-based SNR estimation for wireless channels (IEEE Commun. Lett.)", "Extends M2M4 moment estimation to modulated envelopes for real-time adaptive receiver tuning."),
        ("[30]", "T. R. N. Rao & A. Swami (1994)", "Higher-order statistics in signal processing (IEEE Signal Process. Mag.)", "Formalizes kurtosis and fourth-order cumulants for separating Gaussian noise from tones and impulses."),
    ]),
    ("7. Deep Learning Audio Denoising & Scale-Invariant Metrics", [
        ("[31]", "Y. LeCun, Y. Bengio & G. Hinton (2015)", "Deep learning (Nature)", "Establishes convolutional representation learning for non-linear signal manifolds."),
        ("[32]", "A. van den Oord et al. (2016)", "WaveNet: A generative model for raw audio (arXiv:1609.03499)", "Introduces dilated 1-D convolutions to expand temporal receptive fields without losing sample-level phase resolution."),
        ("[33]", "F. Yu, V. Koltun & T. Funkhouser (2017)", "Dilated residual networks (IEEE CVPR)", "Proves stacked dilated convolutions preserve temporal alignment better than pooling-based encoders."),
        ("[34]", "Y. Luo & N. Mesgarani (2019)", "Conv-TasNet: Surpassing ideal time-frequency masking (IEEE/ACM TASLP)", "Demonstrates lightweight 1-D convolutional encoder-decoder networks outperform spectral masking on raw waveforms."),
        ("[35]", "J. Le Roux, S. Wisdom, H. Erdogan & J. R. Hershey (2019)", "SDR - Half-baked or well done? (IEEE ICASSP)", "Formalizes Scale-Invariant SNR (SI-SNR) as the standard unbiased fidelity metric across detectors with differing gains."),
    ]),
]

tables_html = ""
for sec_title, rows in sections:
    rows_html = ""
    for ref, auth, title, contrib in rows:
        rows_html += f"<tr><td class='c'>{ref}</td><td>{auth}</td><td><i>{title}</i></td><td>{contrib}</td></tr>\n"
    tables_html += f"""
    <h2>{sec_title}</h2>
    <table>
        <thead>
            <tr><th style="width:6%">Ref</th><th style="width:22%">Author(s) &amp; Year</th><th style="width:27%">Title / Venue</th><th style="width:45%">Key Contribution &amp; Relevance</th></tr>
        </thead>
        <tbody>{rows_html}</tbody>
    </table>
    """

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Project 16 Literature Survey (35 Papers)</title>
<style>
    @page {{
        size: A4;
        margin: 16mm 14mm 16mm 14mm;
        @bottom-center {{
            content: counter(page);
            font-family: 'Times New Roman', Times, serif;
            font-size: 9pt;
        }}
    }}
    body {{
        font-family: 'Times New Roman', Times, serif;
        font-size: 9.5pt;
        line-height: 1.35;
        color: #111;
    }}
    h1 {{
        font-size: 15pt;
        text-align: center;
        margin-bottom: 4pt;
    }}
    .meta {{
        text-align: center;
        font-size: 9pt;
        color: #333;
        margin-bottom: 12pt;
        border-bottom: 1pt solid #222;
        padding-bottom: 6pt;
    }}
    h2 {{
        font-size: 10.5pt;
        margin: 10pt 0 4pt 0;
        color: #1a365d;
        border-bottom: 0.5pt solid #ccc;
        padding-bottom: 2pt;
        page-break-after: avoid;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin-bottom: 8pt;
        font-size: 8.5pt;
    }}
    th, td {{
        border: 0.5pt solid #666;
        padding: 3.5pt 5pt;
        vertical-align: top;
        text-align: left;
    }}
    th {{
        background: #f0f4f8;
        font-weight: bold;
    }}
    td.c {{
        text-align: center;
        font-weight: bold;
    }}
    tr {{
        page-break-inside: avoid;
    }}
</style>
</head>
<body>
<h1>Literature Survey (35 Papers): AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation</h1>
<div class="meta">
    <b>Course:</b> Modern Communication Systems (25EC2205E) &bull; <b>KLH University</b> &bull; Department of ECE<br>
    <b>Team:</b> B. Ranga Charvik (2520040108), R. Gnaneshwar (2520040076), P. Kethan (2520040033), H. Hemanth (2520040036)
</div>
{tables_html}
<h2>8. Research Gap &amp; How Project 16 Bridges the Literature</h2>
<table>
    <thead>
        <tr><th style="width:22%">Existing Paradigm</th><th style="width:22%">Strength</th><th style="width:26%">Limitation / Gap</th><th style="width:30%">Project 16 Solution</th></tr>
    </thead>
    <tbody>
        <tr><td><b>Fixed Envelope / IF</b> [1]&ndash;[5]</td><td>Zero misadjustment on clean links</td><td>Fails on tones, impulses &amp; low-SNR AWGN</td><td>Retains optimal linear IF <b>bypass</b> when channel is clean/high-SNR</td></tr>
        <tr><td><b>Standalone NLMS / RLS</b> [11]&ndash;[17]</td><td>Strong on narrowband tones</td><td>Diverges on impulses; adds chatter on clean AWGN</td><td><b>Random Forest</b> routes only tones to quadrature notch, tuned by <b>M2M4 SNR</b></td></tr>
        <tr><td><b>Audio-Stage Denoising</b> [31]&ndash;[34]</td><td>Strong on broadband AWGN</td><td>Impulses ring inside IF filter first; extra CPU cost</td><td><b>RF-stage MAD blanker</b> [18]&ndash;[21] runs before IF filter; <b>1D-CNN</b> runs only on heavy AWGN</td></tr>
        <tr><td><b>Black-Box Deep Receivers</b> [26]&ndash;[27]</td><td>High classification accuracy</td><td>Unexplainable decisions &amp; ignores AM physics</td><td><b>DSB-LC Sideband Asymmetry Theorem</b> + verifiable <b>JSON reasoning trace</b></td></tr>
    </tbody>
</table>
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
