"""Batch augmentations for B3 fine-tuning (PRD §6 M3).

The model's own inference preprocessing (``PhaseNet.annotate_batch_pre``) is a
per-channel, per-window standardisation. That has two consequences:

* A global amplitude gain applied before standardisation cancels exactly, so
  the amplitude augmentation is applied **per component after**
  standardisation (simulating relative component-gain differences).
* Noise is scaled relative to the standardised signal (unit std per channel),
  so the requested SNR is well defined.

Order: jitter (raw waveform) -> caller standardises (the exact inference
code path) -> per-component gain -> additive noise. Jitter moves waveform
content and pick labels together; the caller shifts label times by
``shift_samples / sampling_rate``.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

Tensor = torch.Tensor


def jitter_batch(
    batch: Tensor,
    max_shift_samples: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Random integer shift per window, zero-filling vacated samples.

    ``out[b, :, t] = batch[b, :, t - shift[b]]``; a pick at sample ``j`` moves
    to ``j + shift[b]``. Returns the shifted batch and the shifts.
    """
    if max_shift_samples <= 0:
        return batch, torch.zeros(batch.shape[0], dtype=torch.long)
    n_samples = batch.shape[-1]
    batch_size = batch.shape[0]
    shifts = torch.randint(
        -max_shift_samples,
        max_shift_samples + 1,
        (batch_size,),
        generator=generator,
        dtype=torch.long,
    )
    index = torch.arange(n_samples).unsqueeze(0) - shifts.unsqueeze(1)  # B x N
    valid = (index >= 0) & (index < n_samples)
    clamped = index.clamp(0, n_samples - 1)
    gather_index = clamped.unsqueeze(1).expand(batch_size, batch.shape[1], n_samples)
    shifted = torch.gather(batch, 2, gather_index)
    shifted = shifted * valid.unsqueeze(1).to(shifted.dtype)
    return shifted, shifts


def add_noise(
    batch: Tensor,
    snr_range_db: tuple[float, float],
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Add white Gaussian noise at a uniformly sampled SNR (dB).

    The input is assumed standardised per channel, so signal std is ~1 and
    ``sigma = 10 ** (-SNR / 20)``.
    """
    low, high = (float(value) for value in snr_range_db)
    if high < low:
        raise ValueError("noise_snr_db must be (low, high) with low <= high")
    batch_size = batch.shape[0]
    snr_db = low + (high - low) * torch.rand(
        (batch_size,), generator=generator, dtype=torch.float32
    )
    sigma = torch.pow(torch.tensor(10.0), -snr_db / 20.0)
    noise = torch.randn(batch.shape, generator=generator, dtype=batch.dtype)
    return batch + noise * sigma.view(-1, 1, 1), snr_db


def scale_channels(
    batch: Tensor,
    gain_range: tuple[float, float],
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Per-window, per-component gain, log-uniform in ``gain_range``."""
    low, high = (float(value) for value in gain_range)
    if low <= 0.0 or high < low:
        raise ValueError("channel_gain must be positive with low <= high")
    batch_size, channels, _ = batch.shape
    log_low, log_high = math.log(low), math.log(high)
    uniform = torch.rand(
        (batch_size, channels), generator=generator, dtype=torch.float32
    )
    gain = torch.exp(log_low + (log_high - log_low) * uniform)
    return batch * gain.unsqueeze(-1), gain


def augment_batch(
    batch: Tensor,
    config: dict,
    normalize: Callable[[Tensor], Tensor],
    sampling_rate: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Jitter -> standardise -> per-component gain -> noise.

    Returns the augmented batch and the jitter shifts in samples.

    ``position_jitter_s`` is added to the timing jitter. The stored train
    windows are centred on the automatic-QC P pick, so without it the network
    could learn a fixed P-at-5-s positional shortcut instead of detecting the
    onset. 1.5 s of position jitter makes such a shortcut useless (the ±0.2 s
    metric tolerance is much smaller than the jitter).
    """
    jitter_s = float(config.get("jitter_s", 0.0)) + float(
        config.get("position_jitter_s", 0.0)
    )
    max_shift = int(round(jitter_s * float(sampling_rate)))
    shifted, shifts = jitter_batch(batch, max_shift, generator)
    normalised = normalize(shifted)
    scaled, _ = scale_channels(
        normalised, tuple(config.get("channel_gain", (1.0, 1.0))), generator
    )
    noisy, _ = add_noise(
        scaled, tuple(config.get("noise_snr_db", (100.0, 100.0))), generator
    )
    return noisy, shifts
