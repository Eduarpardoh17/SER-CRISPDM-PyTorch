
import torch
from src.models.cnn import CNN
from src.models.cnn_lstm import CNN_LSTM


def test_cnn_forward():
    x = torch.randn(2, 1, 64, 128)
    m = CNN(n_classes=7)
    y = m(x)
    assert y.shape == (2, 7)


def test_cnn_lstm_forward():
    x = torch.randn(2, 1, 64, 128)
    m = CNN_LSTM(n_classes=7)
    y = m(x)
    assert y.shape == (2, 7)
