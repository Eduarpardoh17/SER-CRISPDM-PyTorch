
from __future__ import annotations
import numpy as np
import librosa


def extract_mfcc(y: np.ndarray, sr: int, n_mfcc: int = 40, duration_sec: int = 3) -> np.ndarray:
    target_len = sr * duration_sec
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc = librosa.util.normalize(mfcc)
    return mfcc.astype(np.float32)
