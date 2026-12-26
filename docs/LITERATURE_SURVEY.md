# Literature Survey (35 Papers) — AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation

**Course:** Modern Communication Systems (`25EC2205E`) — Project 16  
**Institution:** KLH University, Department of Electronics and Communication Engineering  
**Team:** B. Ranga Charvik (`2520040108`), R. Gnaneshwar (`2520040076`), P. Kethan (`2520040033`), H. Hemanth (`2520040036`)

---

## 1. AM Communication Systems & Conventional Receiver Limitations (`[1]–[5]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[1]** | J. G. Proakis & M. Salehi (2002) | *Communication Systems Engineering* | Formalizes DSB-LC AM modulation, carrier power efficiency, and superheterodyne IF filtering; assumes stationary AWGN channels. |
| **[2]** | B. P. Lathi & Z. Ding (2009) | *Modern Digital and Analog Communication Systems* | Derives Hilbert-transform analytic envelope detection and synchronous demodulation; shows envelope detectors suffer severe threshold degradation below $10\text{ dB}$ SNR. |
| **[3]** | S. O. Rice (1944) | "Mathematical analysis of random noise" (*Bell Syst. Tech. J.*) | Establishes foundational Gaussian noise statistics in linear and non-linear communication receivers. |
| **[4]** | S. O. Rice (1948) | "Statistical properties of a sine wave plus random noise" (*Bell Syst. Tech. J.*) | Analyzes envelope statistics of carrier + noise, proving non-linear intermodulation distortion when noise approaches carrier amplitude. |
| **[5]** | A. V. Oppenheim & R. W. Schafer (2009) | *Discrete-Time Signal Processing* | Establishes multirate decimation, anti-aliasing Butterworth filtering, and polyphase resampling used in digital IF-to-baseband receivers. |

---

## 2. Channel Noise & Interference Modeling (`[6]–[10]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[6]** | H. Nyquist (1928) | "Thermal agitation of electric charge in conductors" (*Phys. Rev.*) | Establishes broadband thermal AWGN power spectral density limits in RF front-end amplifiers. |
| **[7]** | D. Middleton (1977) | "Statistical-physical models of electromagnetic interference" (*IEEE Trans. EMC*) | Introduces Class A/B non-Gaussian impulsive EMI models for man-made spark and ignition interference. |
| **[8]** | K. L. Blackard, T. S. Rappaport & C. W. Bostian (1993) | "Measurements and models of radio frequency impulsive noise" (*IEEE JSAC*) | Empirically characterizes impulsive spark arrivals and high peak-to-RMS behavior in wireless channels. |
| **[9]** | M. Ghosh (1996) | "Analysis of the effect of impulse noise on multicarrier and single carrier QAM systems" (*IEEE Trans. Commun.*) | Demonstrates that narrowband IF filters smear sharp RF impulses into long-duration ringing bursts. |
| **[10]** | F. Harris (1978) | "On the use of windows for harmonic analysis with the discrete Fourier transform" (*Proc. IEEE*) | Establishes Hann-windowed spectral leakage suppression for accurate narrowband tone detection. |

---

## 3. Classical Adaptive Filtering: LMS, NLMS, RLS & Notch (`[11]–[17]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[11]** | B. Widrow et al. (1975) | "Adaptive noise cancelling: Principles and applications" (*Proc. IEEE*) | Introduces LMS adaptive noise cancellation (ANC) and adaptive line enhancers; requires a correlated reference or decorrelation delay. |
| **[12]** | B. Widrow & S. D. Stearns (1985) | *Adaptive Signal Processing* | Derives LMS convergence bounds and **misadjustment loss** showing excess MSE in clean/stationary channels. |
| **[13]** | S. Haykin (2013) | *Adaptive Filter Theory* (5th ed.) | Unified mathematical treatment of NLMS ($\mathcal{O}(M)$) and RLS ($\mathcal{O}(M^2)$) Riccati recursion, highlighting convergence vs. complexity tradeoffs. |
| **[14]** | A. H. Sayed (2003) | *Fundamentals of Adaptive Filtering* | Proves numerical stability conditions for RLS covariance matrix updates and forgetting factor $\lambda$ tracking. |
| **[15]** | J. R. Treichler, C. R. Johnson & M. G. Larimore (2001) | *Theory and Design of Adaptive Filters* | Details adaptive notch filter structures for sinusoidal jammer excision without distorting broadband speech. |
| **[16]** | P. S. R. Diniz (2013) | *Adaptive Filtering: Algorithms and Practical Implementation* | Compares step-size normalization in NLMS against variable-forgetting-factor RLS in non-stationary channels. |
| **[17]** | V. J. Mathews (1991) | "Adaptive polynomial filters" (*IEEE Signal Process. Mag.*) | Shows linear adaptive filters fail on non-linear/impulsive distortions and diverge under heavy-tailed spikes. |

---

## 4. Impulse Noise Blanking & Robust Statistics (`[18]–[21]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[18]** | P. J. Huber (1981) | *Robust Statistics* | Establishes outlier-resistant scale estimation, motivating median-based detectors over sample variance. |
| **[19]** | F. R. Hampel (1974) | "The influence curve and its role in robust estimation" (*JASA*) | Formalizes Median Absolute Deviation (MAD) and the $1.4826$ Gaussian consistency factor used in spike thresholding. |
| **[20]** | S. V. Zhidkov (2008) | "Analysis and comparison of several simple impulsive noise mitigation schemes" (*IEEE Trans. Commun.*) | Compares clipping, blanking, and clipping-blanking nonlinearities, proving pre-filter blanking preserves receiver SNR. |
| **[21]** | J. Meng et al. (2012) | "Sparse recovery for impulse noise mitigation in OFDM/radio receivers" (*IEEE Trans. Signal Process.*) | Demonstrates that excising impulses in the time domain prior to frequency/bandpass filtering prevents energy smearing. |

---

## 5. Cognitive Radio, Spectrum Sensing & ML Classification (`[22]–[27]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[22]** | J. Mitola & G. Q. Maguire (1999) | "Cognitive radio: Making software radios more personal" (*IEEE Pers. Commun.*) | Coins the Cognitive Radio paradigm: radios that sense their RF environment and adaptively reconfigure signal chains. |
| **[23]** | S. Haykin (2005) | "Cognitive radio: Brain-empowered wireless communications" (*IEEE JSAC*) | Defines the cognitive cycle (sense $\to$ analyze $\to$ decide $\to$ act) for dynamic interference mitigation. |
| **[24]** | A. Sahai & D. Cabric (2005) | "A tutorial on spectrum sensing: Common misconceptions and future challenges" (*IEEE DySPAN*) | Exposes SNR walls in energy detectors under noise uncertainty, motivating multi-feature statistical sensing. |
| **[25]** | L. Breiman (2001) | "Random forests" (*Machine Learning*) | Introduces bagged decision-tree ensembles with random feature subspacing, providing high accuracy and interpretability on tabular DSP features. |
| **[26]** | T. J. O'Shea, J. Corgan & T. C. Clancy (2016) | "Convolutional radio modulation recognition networks" (*EANN*) | Applies ML/DL to raw RF modulation and channel recognition; black-box CNNs lack explainable routing traces. |
| **[27]** | S. Rajendran et al. (2018) | "Distributed deep learning for spectrum sensing" (*IEEE Trans. Wireless Commun.*) | Demonstrates spectral-feature-driven ML classification across diverse SNR regimes in wireless receivers. |

---

## 6. Non-Data-Aided SNR Estimation (`[28]–[30]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[28]** | D. R. Pauluzzi & N. C. Beaulieu (2000) | "A comparison of SNR estimation techniques for the AWGN channel" (*IEEE Trans. Commun.*) | Benchmarks the blind $M_2M_4$ second-and-fourth-moment SNR estimator, proving accurate online SNR tracking without pilot symbols. |
| **[29]** | R. Matzke (2001) | "Moment-based SNR estimation for wireless communication channels" (*IEEE Commun. Lett.*) | Extends $M_2M_4$ moment estimation to modulated envelopes for real-time adaptive receiver tuning. |
| **[30]** | T. R. N. Rao & A. Swami (1994) | "Higher-order statistics in signal processing and communications" (*IEEE Signal Process. Mag.*) | Formalizes kurtosis ($\gamma_2$) and fourth-order cumulants for separating Gaussian noise ($\gamma_2=3$) from tones and impulses. |

---

## 7. Deep Learning Audio Denoising & Scale-Invariant Metrics (`[31]–[35]`)

| Ref | Author(s) & Year | Title / Focus | Key Contribution & Limitation Identified |
| :---: | :--- | :--- | :--- |
| **[31]** | Y. LeCun, Y. Bengio & G. Hinton (2015) | "Deep learning" (*Nature*) | Establishes convolutional representation learning for non-linear signal manifolds. |
| **[32]** | A. van den Oord et al. (2016) | "WaveNet: A generative model for raw audio" (*arXiv:1609.03499*) | Introduces **dilated 1-D convolutions** to expand temporal receptive fields without losing sample-level phase resolution. |
| **[33]** | F. Yu, V. Koltun & T. Funkhouser (2017) | "Dilated residual networks" (*IEEE CVPR*) | Proves stacked dilated convolutions preserve spatial/temporal alignment better than pooling-based encoders. |
| **[34]** | Y. Luo & N. Mesgarani (2019) | "Conv-TasNet: Surpassing ideal time-frequency magnitude masking" (*IEEE/ACM TASLP*) | Demonstrates that lightweight 1-D convolutional encoder-decoder networks outperform spectral masking on raw waveforms. |
| **[35]** | J. Le Roux, S. Wisdom, H. Erdogan & J. R. Hershey (2019) | "SDR — Half-baked or well done?" (*IEEE ICASSP*) | Formalizes **Scale-Invariant SNR (SI-SNR)** as the standard unbiased fidelity metric across detectors with differing gains. |

---

## 8. Research Gap Summary (How Project 16 Bridges the Literature)

| Existing Approach in Literature | Strength | Core Limitation / Gap | **Project 16 Solution** |
| :--- | :--- | :--- | :--- |
| **Fixed Envelope / IF Receiver** `[1]–[5]` | Zero misadjustment on clean links | Fails on tones, impulses & low-SNR AWGN | Retains linear IF **bypass** when channel is clean/high-SNR |
| **Standalone NLMS / RLS** `[11]–[17]` | Great on narrowband tones | Diverges on impulses; adds misadjustment on clean AWGN | Uses **Random Forest routing** + **quadrature notch** only on tones, tuned by **$M_2M_4$ SNR** |
| **Audio-Stage Denoising** `[31]–[34]` | Strong on broadband AWGN | Impulses ring in IF filter first; unnecessary CPU cost on clean audio | **RF-stage MAD blanker** `[18]–[21]` runs *before* IF filter; **1D-CNN** runs only on heavy AWGN |
| **Black-Box Deep Receivers** `[26]–[27]` | High classification capacity | Unexplainable decisions & no domain physics | **DSB-LC Sideband Asymmetry Theorem** + **JSON reasoning trace** |
