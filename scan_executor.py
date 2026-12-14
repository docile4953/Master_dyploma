#!/usr/bin/env python3

import argparse
import datetime as dt
import json
import random
import shlex
import subprocess
import time

MODE_FLAGS = {"syn": ["-sS"], "connect": ["-sT"], "connect_banner": ["-sT", "-sV"]}


def utcnow():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_ports(greppable):
    results = []
    for line in greppable.splitlines():
        if "Ports:" not in line:
            continue
        for entry in line.split("Ports:", 1)[1].split(","):
            fields = entry.strip().split("/")
            if len(fields) >= 5 and fields[0].isdigit():
                version = (fields[6] if len(fields) > 6 else "").strip()
                results.append((int(fields[0]), fields[1], fields[4] or "?", version))
    return results


def select_ports(plan, target, ledger, rng, explicit, ledgerlib):
    k = plan["scope"]
    if explicit:
        return explicit[:k]
    if plan["target"] == "targeted":
        return ledgerlib.next_ports(ledger, target, k)
    return sorted(rng.sample(range(1, 65536), k))


def build_cmd(plan, ports, target, service_detect):
    flags = list(MODE_FLAGS[plan["scan_mode"]])
    if service_detect and "-sV" not in flags:
        flags.append("-sV")
    cmd = ["nmap"] + flags + ["-p", ",".join(map(str, ports))]
    if plan["delay_ms"] > 0:
        cmd += ["--scan-delay", f"{plan['delay_ms']}ms"]
    if plan["mtu"] > 0:
        cmd += ["--mtu", str(plan["mtu"])]
    cmd += ["-n", "-oG", "-", target]
    return cmd


def report(target, found, scans, scores, eta, elapsed, ledger_path):
    open_ports = {k: v for k, v in found.items() if v[0] == "open"}
    print("\n" + "=" * 60)
    print(f"RECON REPORT — {target}")
    print("=" * 60)
    print(f"{'PORT':<10}{'STATE':<9}{'SERVICE':<16}{'VERSION'}")
    for port in sorted(found):
        state, service, version = found[port]
        print(f"{str(port)+'/tcp':<10}{state:<9}{service:<16}{version}")
    n_open = len(open_ports)
    n_scanned = len(found)
    max_score = max(scores) if scores else 0.0
    verdict = "NOT DETECTED (predicted)" if (eta and max_score <= eta) else \
              ("BORDERLINE" if eta and max_score <= eta * 1.5 else "DETECTED (predicted)")
    print("-" * 60)
    print(f"Summary: {n_open} open / {n_scanned} scanned in {scans} scans, "
          f"{elapsed:.0f}s")
    if eta:
        print(f"Stealth: max anomaly {max_score:.2f} (threshold {eta:.2f}) -> {verdict}")
    print(f"Recon ledger: {ledger_path}")
    print("=" * 60)


parser = argparse.ArgumentParser(description="scan_executor — covert network reconnaissance.")
parser.add_argument("-t", "--target", required=True, help="target (IP/host)")
parser.add_argument("-p", "--policy", default="policy_single.zip", help="trained policy (.zip)")
parser.add_argument("-s", "--surrogate", default="surr_real_single.pt", help="detector model for self-scoring")
parser.add_argument("-n", "--steps", type=int, default=4, help="number of recon rounds")
parser.add_argument("-g", "--gap", type=float, default=130.0, help="pause between steps, s")
parser.add_argument("-k", "--seed-open", default=None,
                    help="known-open ports (OSINT/prior scan): go straight to quiet enumeration, e.g. 22,80,443")
parser.add_argument("-P", "--ports", default=None, help="explicit port list instead of policy selection")
parser.add_argument("-V", "--service-detect", action="store_true", help="add -sV (service versions; slightly noisier)")
parser.add_argument("-L", "--ledger", default=None, help="recon ledger file")
parser.add_argument("-j", "--json", default=None, help="save report as JSON")
parser.add_argument("-R", "--rng-seed", type=int, default=0, help="RNG seed for reproducibility")
parser.add_argument("-d", "--dry-run", action="store_true", help="plan only, no real scans")
args = parser.parse_args()

print(f"[*] Target: {args.target}   Policy: {args.policy}")
print("[!] Use only against authorized systems.\n")

rng = random.Random(args.rng_seed)
explicit = [int(x) for x in args.ports.split(",")] if args.ports else None

import port_ledger as ledgerlib
if not args.ledger:
    args.ledger = f"ledger_{args.target.split('.')[-1]}.json"
ledger = ledgerlib.load(args.ledger)

if args.seed_open:
    seeded = [int(x) for x in args.seed_open.split(",")]
    ledgerlib.record(ledger, args.target, seeded, seeded)
    ledgerlib.save(args.ledger, ledger)
    print(f"[*] Seeded {len(seeded)} known-open ports into the ledger: {seeded}")

# середовище та політику імпортуємо тут, щоб --dry-run не вимагав живого полігону
from stable_baselines3 import PPO
from scan_evasion_env import ScanEvasionEnv
env = ScanEvasionEnv(surrogate_path=args.surrogate, seed=args.rng_seed)
model = PPO.load(args.policy, device="cpu")
eta = float(env.eta)

found, scores, t0, scans = {}, [], time.time(), 0
for step in range(1, args.steps + 1):
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    _, _, _, _, info = env.step(action)
    plan = env._decode(action)
    ports = select_ports(plan, args.target, ledger, rng, explicit, ledgerlib)
    if not ports:
        print(f"[*] Step {step}: no new ports — recon complete.")
        break
    cmd = build_cmd(plan, ports, args.target, args.service_detect)
    scores.append(float(info["score"]))
    tag = "quiet" if info["evaded"] else "noisy"
    print(f"[step {step}/{args.steps}] {plan['scan_mode']}, {len(ports)} ports, "
          f"delay {plan['delay_ms']}ms | predicted score={info['score']:.2f} ({tag})")
    print(f"             {' '.join(shlex.quote(c) for c in cmd)}")
    if args.dry_run:
        continue
    r = subprocess.run(cmd, capture_output=True, text=True)
    scans += 1
    for port, state, service, version in parse_ports(r.stdout or ""):
        if state in ("open", "closed"):
            if port not in found or state == "open":
                found[port] = (state, service, version)
    open_now = [port for port, (state, _, _) in found.items() if state == "open"]
    closed_now = [port for port, (state, _, _) in found.items() if state == "closed"]
    ledgerlib.record(ledger, args.target, open_now + closed_now, open_now)
    ledgerlib.save(args.ledger, ledger)
    if step < args.steps and ports:
        time.sleep(args.gap)

if args.dry_run:
    print("\n[dry-run] no real scans performed.")
else:
    elapsed = time.time() - t0
    report(args.target, found, scans, scores, eta, elapsed, args.ledger)
    if args.json:
        rep = {"target": args.target, "scanned_at": utcnow(), "scans": scans,
               "max_score": max(scores) if scores else None, "eta": eta,
               "ports": [{"port": k, "state": v[0], "service": v[1], "version": v[2]}
                         for k, v in sorted(found.items())]}
        json.dump(rep, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[+] JSON report: {args.json}")
