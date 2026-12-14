#!/usr/bin/env python3

import argparse
import csv
import datetime as dt
import json

import numpy as np
from scapy.all import PcapReader, IP


def iso(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load_truth(path, guard):
    intervals = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        tech = (e.get("technique") or e.get("profile_name", "")).split("__")[0]
        ips = {e["attacker_ip"]} | set(e.get("decoy_ips", []))
        intervals.append((ips, iso(e["ts_start"]) - guard, iso(e["ts_end"]) + guard, tech))
    return intervals


def tech_for(ts, src, dst, intervals):
    for ips, s, e, tech in intervals:
        if s <= ts <= e and (src in ips or dst in ips):
            return tech
    return "unknown"


def read_meta(pcap):
    meta = []
    for pkt in PcapReader(pcap):
        ts = float(pkt.time)
        if IP in pkt:
            ip = pkt[IP]
            meta.append((ts, ip.src, ip.dst))
        else:
            meta.append((ts, "", ""))
    return meta


def run_kitsune(pcap, fm, ad):
    from Kitsune import Kitsune
    kit = Kitsune(pcap, np.inf, 10, fm, ad)
    scores = []
    while True:
        val = kit.proc_next_packet()
        if val == -1:
            break
        scores.append(float(val))
    return scores


parser = argparse.ArgumentParser()
parser.add_argument("--pcap", required=True, help="merged pcap (сирий: train|long2|base)")
parser.add_argument("--n-train", type=int, required=True, help="УСІ пакети benign_train (capinfos -c)")
parser.add_argument("--n-test", type=int, required=True, help="УСІ пакети benign_long2 (capinfos -c)")
parser.add_argument("--truth", required=True)
parser.add_argument("--guard", type=float, default=2.0)
parser.add_argument("--fm-frac", type=float, default=0.2, help="частка grace на feature-mapping")
parser.add_argument("--out-benign", default="scored_kit_benign.csv")
parser.add_argument("--out-attack", default="scored_kit_attack.csv")
args = parser.parse_args()

fm = max(1, int(args.n_train * args.fm_frac))
ad = args.n_train - fm
print(f"[*] grace: FM={fm} AD={ad} (разом {args.n_train})")
rmse = run_kitsune(args.pcap, fm, ad)
meta = read_meta(args.pcap)
n = min(len(rmse), len(meta))
if abs(len(rmse) - len(meta)) > 5:
    print(f"[!] увага: Kitsune={len(rmse)} vs meta={len(meta)} — вирівнюю по {n}. "
rmse = rmse[:n]
meta = meta[:n]

intervals = load_truth(args.truth, args.guard)
n_tr, n_te = args.n_train, args.n_test

with open(args.out_benign, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ts", "src_ip", "label", "profile_name", "anomaly_score"])
    for i in range(n_tr, min(n_tr + n_te, n)):
        ts, src, dst = meta[i]
        w.writerow([ts, src, "benign", "", rmse[i]])

with open(args.out_attack, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ts", "src_ip", "label", "profile_name", "anomaly_score"])
    for i in range(n_tr + n_te, n):
        ts, src, dst = meta[i]
        tech = tech_for(ts, src, dst, intervals)
        lab = "attack" if tech != "unknown" else "benign"
        w.writerow([ts, src, lab, tech, rmse[i]])

print(f"[+] -> {args.out_benign}, {args.out_attack}")

