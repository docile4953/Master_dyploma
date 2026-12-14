#!/usr/bin/env python3

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections import defaultdict

from feature_schema import BASE, feature_cols


def iso_to_epoch(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def to_f(x, d=0.0):
    try:
        return float(x)
    except (ValueError, TypeError):
        return d


def to_i(x, d=0):
    try:
        return int(float(x))
    except (ValueError, TypeError):
        return d


def entropy_bits(counts):
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def load_scan_intervals(truth_path, guard):
    intervals = []
    with open(truth_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            ips = {e["attacker_ip"]} | set(e.get("decoy_ips", []))
            intervals.append((ips, iso_to_epoch(e["ts_start"]) - guard,
                              iso_to_epoch(e["ts_end"]) + guard,
                              e.get("scan_type", ""), e.get("profile_name", "")))
    return intervals


def label_for(src, w_start, w_end, intervals):
    for ips, s, e, stype, pname in intervals:
        if src in ips and not (w_end < s or w_start > e):
            return "attack", stype, pname
    return "benign", "", ""


def base_features_for_source(out_flows, rst_in, synack_in):
    dst_ports = [to_i(f["dst_port"]) for f in out_flows]
    dst_ips = [f["dst_ip"] for f in out_flows]
    pairs = {(f["dst_ip"], to_i(f["dst_port"])) for f in out_flows}
    port_counts = defaultdict(int)
    for port in dst_ports:
        port_counts[port] += 1
    n = len(out_flows)
    syn_out = sum(to_i(f["syn"]) for f in out_flows)
    incomplete = 1.0 - (synack_in / syn_out) if syn_out > 0 else 0.0
    return {
        "n_flows": n, "n_dst_ips": len(set(dst_ips)), "n_dst_ports": len(set(dst_ports)),
        "fan_out": len(pairs), "dst_port_entropy": entropy_bits(list(port_counts.values())),
        "syn_out": syn_out, "rst_in": rst_in, "synack_in": synack_in,
        "incomplete_ratio": max(0.0, min(1.0, incomplete)),
        "uniq_port_rate": len(set(dst_ports)) / n if n else 0.0,
        "mean_pkts": sum(to_i(f["n_pkts"]) for f in out_flows) / n if n else 0.0,
        "mean_bytes": sum(to_i(f["n_bytes"]) for f in out_flows) / n if n else 0.0,
    }


def features_in_subwindow(flows):
    out_by_src = defaultdict(list)
    resp_by_dst = defaultdict(lambda: {"rst": 0, "synack": 0})
    for f in flows:
        out_by_src[f["src_ip"]].append(f)
        agg = resp_by_dst[f["dst_ip"]]
        agg["rst"] += to_i(f["rst"])
        if to_i(f["syn"]) > 0 and to_i(f["ack"]) > 0:
            agg["synack"] += 1
    res = {}
    for src, flows_out in out_by_src.items():
        resp = resp_by_dst.get(src, {"rst": 0, "synack": 0})
        res[src] = base_features_for_source(flows_out, resp["rst"], resp["synack"])
    return res


parser = argparse.ArgumentParser(description="Багатомасштабний екстрактор recon-ознак.")
parser.add_argument("flows")
parser.add_argument("--truth", default=None)
parser.add_argument("--windows", default="5,30,120", help="Масштаби через кому, напр. 5,30,120")
parser.add_argument("--guard", type=float, default=2.0)
parser.add_argument("--out", default="features.csv")
args = parser.parse_args()

scales = [int(x) for x in args.windows.split(",")]
coarse = max(scales)
intervals = load_scan_intervals(args.truth, args.guard) if args.truth else None

with open(args.flows, encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
if not rows:
    sys.exit("Порожній вхід.")

# групуємо потоки за грубим вікном (найширший масштаб)
frames = defaultdict(list)
for r in rows:
    ts = to_f(r.get("ts_start"))
    frames[int(ts // coarse)].append(r)

cols = feature_cols(scales)
out_rows = []
for frame_id in sorted(frames):
    frame_flows = frames[frame_id]
    frame_start = frame_id * coarse

    # для кожного масштабу — максимум BASE по підвікнах ширини W, окремо по джерелах
    per_scale_src = {}
    for W in scales:
        subs = defaultdict(list)
        for f in frame_flows:
            ts = to_f(f["ts_start"])
            sub_id = int((ts - frame_start) // W)
            subs[sub_id].append(f)
        acc = defaultdict(dict)
        for sub_flows in subs.values():
            for src, feat in features_in_subwindow(sub_flows).items():
                cur = acc[src]
                for k, v in feat.items():
                    cur[k] = max(cur.get(k, 0.0), v)
        per_scale_src[W] = acc

    srcs = set()
    for W in scales:
        srcs |= set(per_scale_src[W].keys())

    for src in srcs:
        rec = {"window_id": frame_id, "win_start": round(frame_start, 3), "src_ip": src}
        for W in scales:
            feat = per_scale_src[W].get(src, {c: 0.0 for c in BASE})
            for c in BASE:
                rec[f"{c}_w{W}"] = round(feat.get(c, 0.0), 4)
        if intervals is not None:
            lbl, stype, pname = label_for(src, frame_start, frame_start + coarse, intervals)
            rec["label"] = lbl
            rec["scan_type"] = stype
            rec["profile_name"] = pname
        out_rows.append(rec)

extra = ["label", "scan_type", "profile_name"] if intervals is not None else []
out_cols = ["window_id", "win_start", "src_ip"] + cols + extra
with open(args.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=out_cols)
    w.writeheader()
    w.writerows(out_rows)

print(f"[+] {len(out_rows)} записів, масштаби {scales} -> {args.out}")
if intervals is not None:
    n_atk = sum(1 for r in out_rows if r.get("label") == "attack")
    print(f"    attack={n_atk}, benign={len(out_rows)-n_atk}")
