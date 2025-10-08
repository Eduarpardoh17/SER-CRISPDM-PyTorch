
from __future__ import annotations
from pathlib import Path
import argparse
import time
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from .utils import load_config, ensure_dirs, set_seed, device
from .data.dataset import collect_samples, stratified_split, SERDataset
from .models.cnn import CNN
from .models.rnn import RNN
from .models.lstm import LSTM
from .models.gru import GRU
from .models.cnn_lstm import CNN_LSTM
from .vis import plot_curves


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


def train_epoch(model, loader, criterion, optimizer, dev):
    model.train()
    losses, preds, gts = [], [], []
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward(); optimizer.step()
        losses.append(loss.item())
        preds.extend(logits.argmax(1).detach().cpu().tolist())
        gts.extend(y.detach().cpu().tolist())
    return sum(losses)/len(losses), accuracy_score(gts, preds)


def eval_epoch(model, loader, criterion, dev):
    model.eval()
    losses, preds, gts = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(loss.item())
            preds.extend(logits.argmax(1).cpu().tolist())
            gts.extend(y.cpu().tolist())
    return sum(losses)/len(losses), accuracy_score(gts, preds)


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    set_seed(cfg.get("seed", 42))
    dev = device()

    labels = cfg["labels"]
    raw_root = Path(cfg["data"]["raw_root"]).expanduser()

    samples = collect_samples(raw_root, labels)
    tr_idx, va_idx, te_idx = stratified_split(samples, **cfg["data"]["split"], seed=cfg["seed"])
    train_ds = SERDataset([samples[i] for i in tr_idx], cfg, split="train")
    val_ds = SERDataset([samples[i] for i in va_idx], cfg, split="val")

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False)

    n_feats = cfg["features"].get("n_mels", 64) if cfg["features"]["type"] == "logmel" else cfg["features"].get("n_mfcc", 40)

    model = build_model(
        cfg["model"]["name"], n_classes=len(labels), n_feats=n_feats,
        hidden=cfg["model"]["hidden_size"], num_layers=cfg["model"]["num_layers"], dropout=cfg["model"]["dropout"],
    ).to(dev)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    ensure_dirs(cfg["out"]["dir_logs"], cfg["out"]["dir_models"], cfg["out"]["dir_reports"])
    log_csv = Path(cfg["out"]["dir_logs"]) / f"train_{int(time.time())}.csv"

    best_val = float('inf')
    best_path = Path(cfg["out"]["dir_models"]) / "best.pt"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    patience = cfg["train"]["early_stopping_patience"]
    no_improve = 0

    with open(log_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
        for epoch in range(cfg["train"]["epochs"]):
            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, dev)
            va_loss, va_acc = eval_epoch(model, val_loader, criterion, dev)
            scheduler.step(va_loss)
            history["train_loss"].append(tr_loss); history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc); history["val_acc"].append(va_acc)
            writer.writerow([epoch+1, tr_loss, va_loss, tr_acc, va_acc])
            if va_loss < best_val:
                best_val = va_loss
                torch.save(model.state_dict(), best_path)
                no_improve = 0
            else:
                no_improve += 1
            if no_improve > patience:
                break

    plot_curves(history, Path(cfg["out"]["dir_reports"]) / "curvas" / "curvas.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
