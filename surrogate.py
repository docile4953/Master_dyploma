#!/usr/bin/env python3

import argparse
import csv
import json
import sys

import torch
import torch.nn as nn

from feature_schema import log_mask

# службові колонки (ідентифікатори/мітки); решта числових — ознаки
NON_FEATURE = {"window_id", "win_start", "src_ip", "label", "attack_ratio",
               "run_id", "scan_type", "profile_name"}


def apply_log(X, mask):
    m = torch.tensor(mask, dtype=torch.bool)
    Xl = X.clone()
    Xl[:, m] = torch.log1p(X[:, m].clamp(min=0.0))
    return Xl


def detect_feature_cols(header):
    return [c for c in header if c not in NON_FEATURE]


class AutoEncoder(nn.Module):
    def __init__(self, d, hidden=8, bottleneck=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Linear(bottleneck, hidden), nn.ReLU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def load_features(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("Порожній features.csv")
    return rows


def to_matrix(rows, cols):
    X = [[float(r.get(c, 0) or 0) for c in cols] for r in rows]
    return torch.tensor(X, dtype=torch.float32)


def standardize_fit(X):
    mean = X.mean(0)
    std = X.std(0)
    std[std == 0] = 1.0  # сталі ознаки -> уникаємо ділення на нуль
    return mean, std


def cmd_train(args):
    torch.manual_seed(args.seed)
    rows = load_features(args.features)

    # навчаємо лише на benign; якщо міток немає — весь вхід вважаємо benign
    has_label = "label" in rows[0]
    train_rows = [r for r in rows if (not has_label or r.get("label") == "benign")]
    if not train_rows:
        sys.exit("Немає benign-рядків для навчання сурогата.")
    cols = detect_feature_cols(list(rows[0].keys()))
    print(f"[*] Навчальних benign-рядків: {len(train_rows)} з {len(rows)}; ознак: {len(cols)}")

    X = to_matrix(train_rows, cols)
    mask = log_mask(cols)
    Xt = apply_log(X, mask)
    mean, std = standardize_fit(Xt)
    Xn = (Xt - mean) / std
    print(f"[*] log1p застосовано до {sum(mask)}/{len(cols)} лічильних колонок")

    model = AutoEncoder(len(cols))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    model.train()
    for ep in range(args.epochs):
        opt.zero_grad()
        out = model(Xn)
        loss = loss_fn(out, Xn)
        loss.backward()
        opt.step()
        if (ep + 1) % max(1, args.epochs // 5) == 0:
            print(f"    епоха {ep+1:4d}/{args.epochs}  loss={loss.item():.5f}")

    # поріг eta — перцентиль розподілу похибок на benign
    model.eval()
    with torch.no_grad():
        err = ((model(Xn) - Xn) ** 2).mean(1)
    eta = torch.quantile(err, args.threshold_q).item()
    print(f"[+] Поріг eta (перцентиль {args.threshold_q}) = {eta:.5f}")

    torch.save({
        "state_dict": model.state_dict(),
        "mean": mean, "std": std, "eta": eta,
        "cols": cols, "log_mask": mask,
        "arch": {"d": len(cols), "hidden": 8, "bottleneck": 4},
    }, args.out)
    print(f"[+] Модель збережено -> {args.out}")


def cmd_score(args):
    ckpt = torch.load(args.model, weights_only=False)
    model = AutoEncoder(**ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std, eta, cols = ckpt["mean"], ckpt["std"], ckpt["eta"], ckpt["cols"]
    mask = ckpt.get("log_mask")

    rows = load_features(args.features)
    X = to_matrix(rows, cols)
    Xt = apply_log(X, mask) if mask else X
    Xn = (Xt - mean) / std
    with torch.no_grad():
        err = ((model(Xn) - Xn) ** 2).mean(1)

    out_cols = list(rows[0].keys())
    for c in ("anomaly_score", "detected"):
        if c not in out_cols:
            out_cols.append(c)

    n_det = 0
    for i, r in enumerate(rows):
        score = float(err[i].item())
        det = int(score > eta)
        r["anomaly_score"] = round(score, 6)
        r["detected"] = det
        n_det += det

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[+] Оцінено {len(rows)} рядків; detected={n_det} (eta={eta:.5f}) -> {args.out}")


parser = argparse.ArgumentParser(description="Сурогатний детектор (автокодувальник).")
subparsers = parser.add_subparsers(dest="cmd", required=True)

train_parser = subparsers.add_parser("train")
train_parser.add_argument("--features", required=True)
train_parser.add_argument("--out", default="surrogate.pt")
train_parser.add_argument("--epochs", type=int, default=300)
train_parser.add_argument("--lr", type=float, default=0.01)
train_parser.add_argument("--threshold-q", type=float, default=0.99, help="Перцентиль порога на benign.")
train_parser.add_argument("--seed", type=int, default=0)
train_parser.set_defaults(func=cmd_train)

score_parser = subparsers.add_parser("score")
score_parser.add_argument("--features", required=True)
score_parser.add_argument("--model", default="surrogate.pt")
score_parser.add_argument("--out", default="scored.csv")
score_parser.set_defaults(func=cmd_score)

args = parser.parse_args()
args.func(args)
