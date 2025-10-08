
from __future__ import annotations
import numpy as np
import librosa


def extract_logmel(y: np.ndarray, sr: int, n_mels: int = 64, duration_sec: int = 3) -> np.ndarray:
    target_len = sr * duration_sec
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = librosa.util.normalize(S_db)
    return S_db.astype(np.float32)
