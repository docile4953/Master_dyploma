#!/usr/bin/env python3

import argparse
import csv
import os
import shutil
import subprocess
import tempfile

import numpy as np

import transfer_matrix as tm  # reuse load_ckpt / read / normalize / ae_scores / technique


def behavioral_matrix(benign_csv, scans_csvs, surrogate, q, knn, drop_unknown=False):

    model, mean, std, cols, lm, bottleneck = tm.load_ckpt(surrogate)
    _, Xb = tm.read(benign_csv, cols)
    srows, parts = [], []
    for scan_csv in scans_csvs:
        rws, Xp = tm.read(scan_csv, cols)
        srows += rws
        parts.append(Xp)
    Xs = np.vstack(parts)
    Xbn = tm.normalize(Xb, mean, std, lm)
    Xsn = tm.normalize(Xs, mean, std, lm)

    detectors = {}

    # AE — nonlinear reconstruction (the trained surrogate)
    benign_ae = tm.ae_scores(model, Xbn)
    detectors["AE"] = (lambda Z: tm.ae_scores(model, Z), np.quantile(benign_ae, q))

    # PCA — linear subspace reconstruction, k = AE bottleneck
    mu = Xbn.mean(0)
    _, _, Vt = np.linalg.svd(Xbn - mu, full_matrices=False)
    comp = Vt[:bottleneck]

    def pca_score(Z):
        Zc = Z - mu
        return ((Zc - Zc @ comp.T @ comp) ** 2).mean(1)
    detectors["PCA"] = (pca_score, np.quantile(pca_score(Xbn), q))

    # Mahalanobis — Gaussian distance
    cov = np.cov(Xbn.T) + 1e-6 * np.eye(Xbn.shape[1])
    inv = np.linalg.pinv(cov)

    def maha(Z):
        diff = Z - mu
        return np.einsum("ij,jk,ik->i", diff, inv, diff)
    detectors["Mahalanobis"] = (maha, np.quantile(maha(Xbn), q))

    # kNN — mean distance to k nearest benign (threshold uses held-out neighbors)
    def knn_score(Z):
        d = np.sqrt(((Z[:, None, :] - Xbn[None, :, :]) ** 2).sum(2))
        d.sort(1)
        return d[:, :knn].mean(1)

    def knn_self(Z):
        d = np.sqrt(((Z[:, None, :] - Xbn[None, :, :]) ** 2).sum(2))
        d.sort(1)
        return d[:, 1:knn + 1].mean(1)
    detectors["kNN"] = (knn_score, np.quantile(knn_self(Xbn), q))

    by_tech = {}
    for r, z in zip(srows, Xsn):
        t = tm.technique(r.get("profile_name") or r.get("scan_type"))
        if drop_unknown and (not t or t == "unknown"):
            continue
        by_tech.setdefault(t, []).append(z)

    result = {}
    for t, vecs in by_tech.items():
        Z = np.array(vecs)
        row = {"n": len(vecs)}
        for dn, (fn, thr) in detectors.items():
            scores = fn(Z)
            row[dn] = round(100.0 * float(np.mean(scores > thr)), 0)            # binary flag rate
            row[dn + "_ratio"] = round(float(scores.mean() / thr), 3) if thr else None  # mean score / threshold
        result[t] = row
    return result, list(detectors)


def run_suricata(pcap, extra):
    if not shutil.which("suricata"):
        return None
    out = tempfile.mkdtemp(prefix="suri_")
    cmd = ["suricata", "-r", os.path.abspath(pcap), "-l", out, "-k", "none"] + extra
    subprocess.run(cmd, capture_output=True, text=True)
    eve = os.path.join(out, "eve.json")
    alerts = 0
    if os.path.exists(eve):
        with open(eve, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if '"event_type":"alert"' in line or '"event_type": "alert"' in line:
                    alerts += 1
    else:  # fall back to fast.log
        fast = os.path.join(out, "fast.log")
        if os.path.exists(fast):
            alerts = sum(1 for _ in open(fast, encoding="utf-8", errors="ignore"))
    shutil.rmtree(out, ignore_errors=True)
    return alerts


def run_zeek(pcap):
    if not shutil.which("zeek"):
        return None
    out = tempfile.mkdtemp(prefix="zeek_")
    subprocess.run(["zeek", "-C", "-r", os.path.abspath(pcap)], cwd=out,
                   capture_output=True, text=True)

    def count(log):
        path = os.path.join(out, log)
        if not os.path.exists(path):
            return 0
        return sum(1 for ln in open(path, encoding="utf-8", errors="ignore")
                   if ln.strip() and not ln.startswith("#"))
    res = (count("notice.log"), count("weird.log"))
    shutil.rmtree(out, ignore_errors=True)
    return res


parser = argparse.ArgumentParser(description="compare_all — our method vs classic, behavioral detectors + real IDS.")
parser.add_argument("-s", "--surrogate", default="surr_real_single.pt", help="AE checkpoint for behavioral scoring")
parser.add_argument("-b", "--benign", default=None, help="benign features csv (enables behavioral matrix)")
parser.add_argument("-S", "--scans", action="append", default=[],
                    help="scan features csv (repeatable, e.g. -S feat_base.csv -S feat_agent.csv)")
parser.add_argument("-p", "--pcap", action="append", default=[], metavar="LABEL=PATH",
                    help="technique pcap for IDS scoring; repeatable, e.g. -p agent=known.pcapng")
parser.add_argument("-q", "--q", type=float, default=0.99, help="benign threshold percentile (~1% FPR)")
parser.add_argument("-k", "--knn", type=int, default=5, help="k for kNN detector")
parser.add_argument("--drop-unknown", action="store_true",
                    help="відкинути benign-рядки scan-CSV (ціль/децої/інфра -> техніка 'unknown')")
parser.add_argument("--scores", action="store_true",
                    help="show mean-score/threshold ratio per detector instead of binary flag %% "
                         "(reveals the margin when flag rates saturate at 100%%)")
parser.add_argument("--suricata-arg", action="append", default=[], help="extra arg passed to suricata (repeatable)")
parser.add_argument("-o", "--out", default="compare_all.csv", help="output csv")
args = parser.parse_args()

# behavioral side
beh, det_names = ({}, ["AE", "PCA", "Mahalanobis", "kNN"])
if args.benign and args.scans:
    beh, det_names = behavioral_matrix(args.benign, args.scans, args.surrogate, args.q, args.knn, args.drop_unknown)
elif args.benign or args.scans:
    print("[!] Behavioral matrix needs BOTH --benign and --scans; skipping it.")

# IDS side
ids = {}
suri_ok = shutil.which("suricata") is not None
zeek_ok = shutil.which("zeek") is not None
if args.pcap and not (suri_ok or zeek_ok):
    print("[!] Neither suricata nor zeek found in PATH — IDS columns will be N/A.")
for item in args.pcap:
    if "=" not in item:
        print(f"[!] --pcap expects LABEL=PATH, got '{item}'; skipping.")
        continue
    label, path = item.split("=", 1)
    if not os.path.exists(path):
        print(f"[!] pcap not found: {path}; skipping.")
        continue
    print(f"[*] IDS scoring '{label}' <- {path}")
    sa = run_suricata(path, args.suricata_arg)
    zk = run_zeek(path)
    ids[label] = {"suricata": sa, "zeek_notice": (zk[0] if zk else None),
                  "zeek_weird": (zk[1] if zk else None)}

# merge keys: every technique seen on either side
techs = sorted(set(beh) | set(ids))
if not techs:
    print("[!] No input produced any rows. Give --benign/--scans and/or --pcap.")
    raise SystemExit(1)


def cell(v):
    return "N/A" if v is None else (f"{v:.0f}%" if isinstance(v, float) else str(v))


def beh_cell(b, d):
    if args.scores:
        v = b.get(d + "_ratio")
        return "N/A" if v is None else f"{v:.2f}x"
    return cell(b.get(d))


hdr = f"{'technique':20s} {'n':>3} " + " ".join(f"{d:>7s}" for d in det_names) + \
      f" {'Suricata':>9s} {'Zeek(N)':>8s} {'Zeek(W)':>8s}"
print("\n" + "=" * len(hdr))
print(hdr)
print("-" * len(hdr))
rows_out = []
for t in techs:
    b = beh.get(t, {})
    i = ids.get(t, {})
    n = b.get("n", "")
    beh_cells = [beh_cell(b, d) for d in det_names]
    line = f"{t:20s} {str(n):>3} " + " ".join(f"{c:>7s}" for c in beh_cells) + \
           f" {cell(i.get('suricata')):>9s} {cell(i.get('zeek_notice')):>8s} {cell(i.get('zeek_weird')):>8s}"
    print(line)
    rows_out.append({"technique": t, "n": n,
                     **{d: b.get(d) for d in det_names},
                     **{d + "_ratio": b.get(d + "_ratio") for d in det_names},
                     "suricata_alerts": i.get("suricata"),
                     "zeek_notice": i.get("zeek_notice"),
                     "zeek_weird": i.get("zeek_weird")})
print("=" * len(hdr))
if args.scores:
    print(f"[i] detector cells = mean anomaly score / threshold (>1.00x means above the "
          f"~{(1-args.q)*100:.0f}% FPR line). Lower is stealthier; the margin shows even when flag %% saturates.")
else:
    print(f"[i] detector cells = % of windows flagged (>{(1-args.q)*100:.0f}% FPR threshold); "
          f"IDS cells = raw event counts. Lower is stealthier.")

with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["technique", "n"] + det_names +
                       [d + "_ratio" for d in det_names] +
                       ["suricata_alerts", "zeek_notice", "zeek_weird"])
    w.writeheader()
    w.writerows(rows_out)
print(f"[+] -> {args.out}")
