
from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from .augment import apply_augmentation
from ..features.mfcc import extract_mfcc
from ..features.logmel import extract_logmel


class AudioSample:
    def __init__(self, path: Path, label_idx: int):
        self.path = path
        self.label_idx = label_idx


def collect_samples(raw_root: Path, labels: List[str]):
    samples = []
    for li, lab in enumerate(labels):
        lab_dir = raw_root / lab
        for wav in sorted(list(lab_dir.rglob("*.wav")) + list(lab_dir.rglob("*.mp3"))):
            samples.append(AudioSample(wav, li))
    return samples


def stratified_split(samples, train=0.7, val=0.15, test=0.15, seed=42):
    y = [s.label_idx for s in samples]
    idx = list(range(len(samples)))
    train_idx, tmp_idx, _, y_tmp = train_test_split(idx, y, test_size=(1 - train), stratify=y, random_state=seed)
    val_rel = val / (val + test)
    val_idx, test_idx, _, _ = train_test_split(tmp_idx, y_tmp, test_size=(1 - val_rel), stratify=y_tmp, random_state=seed)
    return train_idx, val_idx, test_idx


class SERDataset(Dataset):
    def __init__(self, samples, cfg: dict, split: str = "train"):
        self.samples = samples
        self.cfg = cfg
        self.split = split
        self.sr = cfg.get("sample_rate", 16000)
        self.duration = cfg.get("duration_sec", 3)
        self.features = cfg.get("features", {"type": "logmel", "n_mfcc": 40, "n_mels": 64})
        self.aug = cfg.get("data", {}).get("augmentation", {}) if split == "train" else {"enabled": False}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        y, sr = librosa.load(s.path, sr=self.sr)
        y = apply_augmentation(y, self.sr, self.aug)
        if self.features["type"] == "mfcc":
            feat = extract_mfcc(y, sr=self.sr, n_mfcc=self.features.get("n_mfcc", 40), duration_sec=self.duration)
        else:
            feat = extract_logmel(y, sr=self.sr, n_mels=self.features.get("n_mels", 64), duration_sec=self.duration)
        x = torch.tensor(feat).unsqueeze(0)  # 1 x F x T
        y_label = torch.tensor(s.label_idx).long()
        return x, y_label
