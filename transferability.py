#!/usr/bin/env python3

import argparse
import csv
import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.covariance import EmpiricalCovariance

from scan_evasion_env import ScanEvasionEnv
from feature_schema import log_mask


def load_matrix(csv_path, cols):
    X = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            X.append([float(r.get(c, 0) or 0) for c in cols])
    return np.array(X, dtype=np.float64)


def make_preproc(Xb_raw, mask):
    Xl = Xb_raw.copy()
    m = np.array(mask, dtype=bool)
    Xl[:, m] = np.log1p(np.clip(Xl[:, m], 0, None))
    mean, std = Xl.mean(0), Xl.std(0)
    std[std == 0] = 1.0

    def preproc(X_raw):
        Xl = X_raw.copy().astype(np.float64)
        Xl[:, m] = np.log1p(np.clip(Xl[:, m], 0, None))
        return (Xl - mean) / std
    return preproc


def thr_99(scores):
    return float(np.quantile(scores, 0.99))


parser = argparse.ArgumentParser()
parser.add_argument("--surrogate", default="surr_single.pt")
parser.add_argument("--benign", default="benign_single.csv")
parser.add_argument("--policy", default="policy_single.zip")
parser.add_argument("--out", default="transfer_matrix.png")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

env = ScanEvasionEnv(surrogate_path=args.surrogate)
cols = env.cols
mask = log_mask(cols)

# benign -> поділ fit / calib
Xb_raw = load_matrix(args.benign, cols)
rng.shuffle(Xb_raw)
n_fit = int(len(Xb_raw) * 0.7)
Xb_fit_raw, Xb_cal_raw = Xb_raw[:n_fit], Xb_raw[n_fit:]
preproc = make_preproc(Xb_fit_raw, mask)
Xb_fit, Xb_cal = preproc(Xb_fit_raw), preproc(Xb_cal_raw)

# повний перебір конфігурацій сканера -> сирі ознаки
dims = [range(n) for n in env.action_space.nvec]
knobs_list = [env._decode(np.array(a)) for a in itertools.product(*dims)]
Xs_raw = np.array([env._features_from_knobs(*k) for k in knobs_list], dtype=np.float64)
Xs = preproc(Xs_raw)
vanilla_raw = env._features_from_knobs(0, 0, 0, 64, 0, 0)

# детермінована конфігурація агента — її виключимо з навчання RF
from stable_baselines3 import PPO
model = PPO.load(args.policy, device="cpu")
obs, _ = env.reset()
a_agent, _ = model.predict(obs, deterministic=True)
agent_knobs = env._decode(a_agent)
agent_raw = env._features_from_knobs(*agent_knobs)
agent_vec = preproc(agent_raw.reshape(1, -1))

# 50/50 поділ конфігурацій: train для RF vs eval переносимості
idx = rng.permutation(len(knobs_list))
half = len(idx) // 2
train_i, eval_i = idx[:half], idx[half:]
agent_tuple = tuple(np.round(agent_raw, 4))
train_i = np.array([i for i in train_i
                    if tuple(np.round(Xs_raw[i], 4)) != agent_tuple])  # виключити конфіг агента

# кожен детектор -> (score_scan[eval], threshold, score(vec), detect_vanilla)
detectors = {}

# 1) AE (сурогат навчання) — рідним шляхом env._score
ae_scan = np.array([env._score(Xs_raw[i])[0] for i in eval_i])
detectors["AE"] = (ae_scan, env.eta,
                   env._score(agent_raw)[0], env._score(vanilla_raw)[0] > env.eta)

# 2) Isolation Forest
IF = IsolationForest(n_estimators=200, contamination=0.01, random_state=args.seed).fit(Xb_fit)
if_cal = -IF.score_samples(Xb_cal)
t = thr_99(if_cal)
detectors["IF"] = (-IF.score_samples(Xs[eval_i]), t,
                   float(-IF.score_samples(agent_vec)[0]),
                   (-IF.score_samples(preproc(vanilla_raw.reshape(1, -1)))[0]) > t)

# 3) One-Class SVM
OC = OneClassSVM(nu=0.01, gamma="scale").fit(Xb_fit)
t = thr_99(-OC.decision_function(Xb_cal))
detectors["OCSVM"] = (-OC.decision_function(Xs[eval_i]), t,
                      float(-OC.decision_function(agent_vec)[0]),
                      (-OC.decision_function(preproc(vanilla_raw.reshape(1, -1)))[0]) > t)

# 4) Mahalanobis
COV = EmpiricalCovariance().fit(Xb_fit)
t = thr_99(COV.mahalanobis(Xb_cal))
detectors["Mahalanobis"] = (COV.mahalanobis(Xs[eval_i]), t,
                            float(COV.mahalanobis(agent_vec)[0]),
                            COV.mahalanobis(preproc(vanilla_raw.reshape(1, -1)))[0] > t)

# 5) Random Forest (supervised): benign=0, scan(train-половина)=1
Xtr = np.vstack([Xb_fit, Xs[train_i]])
ytr = np.r_[np.zeros(len(Xb_fit)), np.ones(len(train_i))]
RF = RandomForestClassifier(n_estimators=200, random_state=args.seed).fit(Xtr, ytr)
t = thr_99(RF.predict_proba(Xb_cal)[:, 1])  # поріг на 1% FPR benign
detectors["RF"] = (RF.predict_proba(Xs[eval_i])[:, 1], t,
                   float(RF.predict_proba(agent_vec)[0, 1]),
                   RF.predict_proba(preproc(vanilla_raw.reshape(1, -1)))[0, 1] > t)

names = list(detectors)

# булеві маски ухилення (score <= threshold) на eval-конфігураціях
evade = {n: (detectors[n][0] <= detectors[n][1]) for n in names}

print(f"\n{'='*70}\nПЕРЕНОСИМІСТЬ УХИЛЕННЯ  (агент навчено ЛИШЕ проти AE)\n{'='*70}")
print(f"{'детектор':14s} {'сімейство':16s} {'ловить наївний':15s} {'пропускає (eval)':18s} {'конфіг агента'}")
fam = {"AE": "автокодувальник", "IF": "дерева(ensemble)", "OCSVM": "ядровий SVM",
       "Mahalanobis": "гаусів", "RF": "supervised"}
for n in names:
    rate = 100 * evade[n].mean()
    ag_sc, thr = detectors[n][2], detectors[n][1]
    ag = "УХИЛЕННЯ ✓" if ag_sc <= thr else "спіймано ✗"
    van = "так" if detectors[n][3] else "НІ(!)"
    print(f"{n:14s} {fam[n]:16s} {van:15s} {rate:6.1f}%            {ag}")

# матриця переносимості M[i][j]: серед конфіг., що обходять i, скільки обходять j
M = np.zeros((len(names), len(names)))
for i, ni in enumerate(names):
    base = evade[ni]
    denom = base.sum()
    for j, nj in enumerate(names):
        M[i, j] = (base & evade[nj]).sum() / denom if denom > 0 else 0.0

print(f"\nМатриця переносимості: рядок=навчено/обходить, стовпець=чи обходить також (частка)")
print("            " + " ".join(f"{n[:5]:>6s}" for n in names))
for i, ni in enumerate(names):
    print(f"{ni:11s} " + " ".join(f"{M[i,j]*100:5.0f}%" for j in range(len(names))))

# теплокарта
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(M * 100, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=30, ha="right")
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{M[i,j]*100:.0f}", ha="center", va="center",
                color="black", fontsize=10)
ax.set_xlabel("...чи обходить ТАКОЖ цей детектор")
ax.set_ylabel("Конфігурації, що обходять цей детектор...")
ax.set_title("Переносимість ухилення між сімействами детекторів (%)")
fig.colorbar(im, label="частка конфігурацій, %")
fig.tight_layout()
fig.savefig(args.out, dpi=130)
print(f"\n[+] Теплокарту збережено -> {args.out}")
