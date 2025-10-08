
import numpy as np
from src.features.mfcc import extract_mfcc
from src.features.logmel import extract_logmel

def test_mfcc_shape():
    y = np.random.randn(16000 * 3)
    mfcc = extract_mfcc(y, 16000, n_mfcc=40, duration_sec=3)
    assert mfcc.shape[0] == 40

def test_logmel_shape():
    y = np.random.randn(16000 * 3)
    mel = extract_logmel(y, 16000, n_mels=64, duration_sec=3)
    assert mel.shape[0] == 64
