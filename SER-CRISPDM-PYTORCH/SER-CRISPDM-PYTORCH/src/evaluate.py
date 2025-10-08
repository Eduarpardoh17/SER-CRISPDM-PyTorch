
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
from .utils import load_config, set_seed, device
from .data.dataset import collect_samples, stratified_split, SERDataset
from .models.cnn import CNN
from .models.rnn import RNN
from .models.lstm import LSTM
from .models.gru import GRU
from .models.cnn_lstm import CNN_LSTM
from .vis import plot_confusion


def build_model(name: str, n_classes: int, n_feats: int, hidden: int, num_layers: int, dropout: float):
    if name == "cnn":
        return CNN(n_classes, dropout)
    if name == "rnn":
        return RNN(n_feats, n_classes, hidden, num_layers, dropout)
    if name == "lstm":
        return LSTM(n_feats, n_classes, hidden, num_layers, dropout)
    if name == "gru":
        return GRU(n_feats, n_classes, hidden, num_layers, dropout)
    if name == "cnn_lstm":
        return CNN_LSTM(n_classes, hidden, num_layers, dropout)
    raise ValueError(f"Modelo no soportado: {name}")


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    dev = device()

    labels = cfg["labels"]
    samples = collect_samples(Path(cfg["data"]["raw_root"]), labels)
    _, _, te_idx = stratified_split(samples, **cfg["data"]["split"], seed=cfg["seed"])
    test_ds = SERDataset([samples[i] for i in te_idx], cfg, split="test")
    test_loader = DataLoader(test_ds, batch_size=cfg["train"]["batch_size"], shuffle=False)

    n_feats = cfg["features"].get("n_mels", 64) if cfg["features"]["type"] == "logmel" else cfg["features"].get("n_mfcc", 40)
    model = build_model(cfg["model"]["name"], n_classes=len(labels), n_feats=n_feats,
                        hidden=cfg["model"]["hidden_size"], num_layers=cfg["model"]["num_layers"], dropout=cfg["model"]["dropout"]).to(dev)

    best_path = Path(cfg["out"]["dir_models"]) / "best.pt"
    model.load_state_dict(torch.load(best_path, map_location=dev))
    model.eval()

    all_preds, all_gts = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(dev)
            logits = model(x)
            preds = logits.argmax(1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_gts.extend(y.numpy().tolist())

    acc = accuracy_score(all_gts, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_gts, all_preds, average='macro', zero_division=0)

    cm = confusion_matrix(all_gts, all_preds)
    out_dir = Path(cfg["out"]["dir_reports"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(all_gts, all_preds, target_names=labels, zero_division=0))
        f.write(f"\nMacro: acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}\n")

    plot_confusion(cm, labels, out_dir / "confusion_matrix.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
