"""Lightweight CPU-friendly PyTorch 1D-CNN Autoencoder for baseband audio denoising.

Project 16: AI-Based Adaptive AM Receiver with Intelligent Noise Cancellation
KLH University — Department of ECE (Modern Communication Systems, 25EC2205E)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from signal_sim import (
    AUDIO_SAMPLE_RATE,
    CARRIER_FREQ,
    DEFAULT_SEED,
    IF_BANDWIDTH,
    RF_SAMPLE_RATE,
    demodulate_am,
    generate_message,
    inject_noise,
    modulate_am,
    resample_to_rf,
)

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "denoiser_1dcnn.pt"


class Conv1DDenoiser(nn.Module):
    """Compact 6-layer dilated 1-D convolutional autoencoder (~63k params)."""

    def __init__(self, hidden_dim: int = 24):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2, dilation=1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=5, padding=4, dilation=2),
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=5, padding=8, dilation=4),
            nn.LeakyReLU(0.1),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=5, padding=8, dilation=4),
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=5, padding=4, dilation=2),
            nn.LeakyReLU(0.1),
            nn.Conv1d(hidden_dim, 1, kernel_size=5, padding=2, dilation=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_denoiser(
    save_path: Path | str = DEFAULT_WEIGHTS_PATH,
    epochs: int = 12,
    num_clips: int = 60,
    seed: int = DEFAULT_SEED,
) -> Conv1DDenoiser:
    """Train the 1D-CNN denoiser on synthetic AM AWGN pairs (CPU-fast)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = Conv1DDenoiser(hidden_dim=24)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    clean_list = []
    noisy_list = []

    for i in range(num_clips):
        sig_type = "multitone" if i % 2 == 0 else "speech_like"
        _, m_aud = generate_message(0.05, AUDIO_SAMPLE_RATE, sig_type, seed=seed + i)
        t_rf, m_rf = resample_to_rf(m_aud, AUDIO_SAMPLE_RATE, RF_SAMPLE_RATE)
        s_rf = modulate_am(t_rf, m_rf, CARRIER_FREQ)

        _, clean_demod = demodulate_am(s_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)
        snr = float(rng.uniform(2.0, 14.0))
        r_rf, _ = inject_noise(s_rf, t_rf, "awgn", snr, seed=seed + 100 + i)
        _, noisy_demod = demodulate_am(r_rf, RF_SAMPLE_RATE, AUDIO_SAMPLE_RATE, CARRIER_FREQ, IF_BANDWIDTH)

        scale = np.max(np.abs(clean_demod)) + 1e-9
        clean_list.append((clean_demod / scale).astype(np.float32))
        noisy_list.append((noisy_demod / scale).astype(np.float32))

    X = torch.tensor(np.stack(noisy_list)).unsqueeze(1)  # (B, 1, T)
    Y = torch.tensor(np.stack(clean_list)).unsqueeze(1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, Y)
        loss.backward()
        optimizer.step()

    model.eval()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    return model


def load_denoiser(weights_path: Path | str = DEFAULT_WEIGHTS_PATH) -> Conv1DDenoiser:
    """Load saved PyTorch weights or train if missing."""
    weights_path = Path(weights_path)
    model = Conv1DDenoiser(hidden_dim=24)
    if not weights_path.exists():
        return train_denoiser(save_path=weights_path)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def denoise_audio(audio: np.ndarray, model: Optional[Conv1DDenoiser] = None) -> np.ndarray:
    """Run CPU inference on a 1-D baseband audio frame."""
    if model is None:
        model = load_denoiser()
    sig = np.asarray(audio, dtype=np.float32)
    scale = float(np.max(np.abs(sig))) + 1e-9
    x_t = torch.from_numpy(sig / scale).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        y_t = model(x_t)
    return (y_t.squeeze(0).squeeze(0).numpy() * scale).astype(np.float64)
