#!/usr/bin/env python3

import argparse
import re
import numpy as np
import pandas as pd


def auc_mw(pos, neg):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    sorted_v = allv[order]
    ranks_sorted = np.empty(len(allv), float)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2.0 + 1.0  # 1-based середній ранг
        i = j + 1
    ranks = np.empty(len(allv), float)
    ranks[order] = ranks_sorted
    r_pos = ranks[:n_pos].sum()
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def tpr_at_fpr(pos, neg, fpr):
    neg = np.asarray(neg, float)
    pos = np.asarray(pos, float)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), float("nan")
    thr = np.quantile(neg, 1.0 - fpr)
    return float((pos > thr).mean()), float(thr)


def tech_of(name):
    return re.sub(r"__r\d+$", "", str(name)) if name else "unknown"


parser = argparse.ArgumentParser()
parser.add_argument("--benign", required=True, help="scored ЧИСТИЙ benign (негативи)")
parser.add_argument("--attack", required=True, help="scored атакувальний набір (label, profile_name, score)")
parser.add_argument("--score-col", default="anomaly_score")
parser.add_argument("--out", default="roc_metrics.csv")
args = parser.parse_args()

benign = pd.read_csv(args.benign)
attack = pd.read_csv(args.attack)
score_col = args.score_col
neg = benign[score_col].astype(float).values

attacks = attack[attack.get("label", "attack") == "attack"].copy() if "label" in attack else attack.copy()
attacks["tech"] = attacks["profile_name"].map(tech_of) if "profile_name" in attacks else "attack"

rows = []

# усі атаки проти чистого benign
allpos = attacks[score_col].astype(float).values
t1, thr1 = tpr_at_fpr(allpos, neg, 0.01)
t01, thr01 = tpr_at_fpr(allpos, neg, 0.001)
rows.append(["ALL_ATTACK", len(allpos), round(auc_mw(allpos, neg), 4),
             round(t1, 4), round(t01, 4)])

# покатегорійно
for tech, g in attacks.groupby("tech"):
    pos = g[score_col].astype(float).values
    t1, _ = tpr_at_fpr(pos, neg, 0.01)
    t01, _ = tpr_at_fpr(pos, neg, 0.001)
    rows.append([tech, len(pos), round(auc_mw(pos, neg), 4),
                 round(t1, 4), round(t01, 4)])

df = pd.DataFrame(rows, columns=["technique", "n", "ROC_AUC", "TPR@FPR=1%", "TPR@FPR=0.1%"])
df = df.sort_values("ROC_AUC").reset_index(drop=True)
print(f"[i] benign-негативів: {len(neg)}  | поріг@1%={thr1:.5f}  поріг@0.1%={thr01:.5f}")
print(df.to_string(index=False))
df.to_csv(args.out, index=False)
print(f"[+] -> {args.out}")
print("[i] ROC-AUC: 0.5 = детектор сліпий (ідеальне ухилення), 1.0 = ловить усе.")
print("[i] Нижчий ROC-AUC/TPR = тихіша техніка.")
