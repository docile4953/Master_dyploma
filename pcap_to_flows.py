#!/usr/bin/env python3

import argparse
import csv
import sys

from scapy.all import PcapReader, IP, TCP, UDP



parser = argparse.ArgumentParser(description="PCAP -> потоки (CSV).")
parser.add_argument("pcap")
parser.add_argument("--out", default="flows.csv")
args = parser.parse_args()

flows = {}
n_seen = 0
with PcapReader(args.pcap) as pr:
    for pkt in pr:
        n_seen += 1
        if n_seen % 500000 == 0:
            print(f"    ... опрацьовано {n_seen:,} пакетів, потоків: {len(flows):,}", flush=True)
        if IP not in pkt:
            continue
        ip = pkt[IP]
        if TCP in pkt:
            l4, proto = pkt[TCP], "tcp"
            sport, dport = int(l4.sport), int(l4.dport)
            flags = int(l4.flags)
        elif UDP in pkt:
            l4, proto = pkt[UDP], "udp"
            sport, dport = int(l4.sport), int(l4.dport)
            flags = 0
        else:
            continue

        key = (ip.src, ip.dst, sport, dport, proto)
        ts = float(pkt.time)
        flow = flows.get(key)
        if flow is None:
            flows[key] = flow = {
                "src_ip": ip.src, "dst_ip": ip.dst,
                "src_port": sport, "dst_port": dport, "proto": proto,
                "ts_start": ts, "ts_end": ts,
                "n_pkts": 0, "n_bytes": 0,
                "syn": 0, "ack": 0, "rst": 0, "fin": 0,
            }
        flow["ts_start"] = min(flow["ts_start"], ts)
        flow["ts_end"] = max(flow["ts_end"], ts)
        flow["n_pkts"] += 1
        flow["n_bytes"] += len(pkt)
        if proto == "tcp":
            if flags & 0x02:
                flow["syn"] += 1
            if flags & 0x10:
                flow["ack"] += 1
            if flags & 0x04:
                flow["rst"] += 1
            if flags & 0x01:
                flow["fin"] += 1

cols = ["flow_id", "ts_start", "ts_end", "src_ip", "dst_ip",
        "src_port", "dst_port", "proto", "n_pkts", "n_bytes",
        "syn", "ack", "rst", "fin"]
with open(args.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for i, (key, flow) in enumerate(sorted(flows.items(), key=lambda kv: kv[1]["ts_start"])):
        flow["flow_id"] = i
        w.writerow(flow)

print(f"[+] {len(flows)} потоків -> {args.out}")
