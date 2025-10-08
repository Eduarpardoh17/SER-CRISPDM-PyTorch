
from __future__ import annotations
import numpy as np
import librosa


def add_noise(y: np.ndarray, std: float = 0.005) -> np.ndarray:
    return y + np.random.normal(0, std, size=y.shape)


def pitch_shift(y: np.ndarray, sr: int, steps: int = 2) -> np.ndarray:
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)


def time_stretch(y: np.ndarray, rate: float = 0.9) -> np.ndarray:
    return librosa.effects.time_stretch(y, rate=rate)


def apply_augmentation(y: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    if not cfg.get("enabled", False):
        return y
    y_aug = y.copy()
    if cfg.get("noise_std"):
        y_aug = add_noise(y_aug, cfg["noise_std"])
    if cfg.get("pitch_steps"):
        y_aug = pitch_shift(y_aug, sr, cfg["pitch_steps"])
    if cfg.get("time_stretch"):
        y_aug = time_stretch(y_aug, cfg["time_stretch"])
    return y_aug
