#!/usr/bin/env python3

import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scan_evasion_env import ScanEvasionEnv


def enumerate_plans(env):
    records = []
    for combo in itertools.product(*(range(n) for n in env.action_space.nvec)):
        action = np.array(combo, dtype=int)
        _, reward, _, _, info = env.step(action)
        score = info["score"]
        records.append({
            "action": action,
            "score": score,
            "ratio": score / env.eta if env.eta else float("inf"),
            "evaded": info["evaded"],
            "reward": reward,
            "recon": info["recon"],
            "overhead": info["overhead"],
            "knobs": info["knobs"],
        })
    return records


def best_evaded(records):
    evaded = [r for r in records if r["evaded"]]
    if evaded:
        return max(evaded, key=lambda r: r["reward"]), True
    # жоден план не влазить під поріг — беремо найтихіший для діагностики
    return min(records, key=lambda r: r["score"]), False


def max_recon_evaded(records):
    evaded = [r for r in records if r["evaded"]]
    if not evaded:
        return None
    best_scope = max(r["recon"] for r in evaded)
    cands = [r for r in evaded if r["recon"] == best_scope]
    return min(cands, key=lambda r: r["score"])


def budget_curve(records):
    curve = {}
    for r in records:
        scope = r["recon"]
        if scope not in curve or r["ratio"] < curve[scope]["ratio"]:
            curve[scope] = {"ratio": r["ratio"], "evaded": r["evaded"], "knobs": r["knobs"]}
    return dict(sorted(curve.items()))


def fmt_knobs(k):
    return (f"mode={k['scan_mode']:<15} scope={k['scope']:<4} target={k['target']:<9} "
            f"delay={k['delay_ms']}ms mtu={k['mtu']} dlen={k['dlen']}")


def score_action(env, action):
    _, reward, _, _, info = env.step(np.array(action, dtype=int))
    ratio = info["score"] / env.eta if env.eta else float("inf")
    return info["score"], ratio, info["evaded"]


parser = argparse.ArgumentParser(description="точний планувальник прихованого сканування + аудит")
parser.add_argument("--surrogate", default="surr_real_single.pt",
                    help="детектор, ПРОТИ якого планується скан (зазвичай одномасштабний)")
parser.add_argument("--audit-surrogate", default=None,
                    help="другий детектор для аудиту того ж плану (зазвичай багатомасштабний)")
parser.add_argument("--top", type=int, default=8, help="скільки найкращих планів показати")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

env = ScanEvasionEnv(surrogate_path=args.surrogate, seed=args.seed)
records = enumerate_plans(env)
best, feasible = best_evaded(records)
scales = env.scales

print("=" * 72)
print(f"ПЛАНУВАННЯ проти детектора: {args.surrogate}")
print(f"  масштаби детектора: {scales} s   |   поріг eta = {env.eta:.4f}")
print(f"  перебрано планів: {len(records)} (повний простір дій, без RL)")
print("=" * 72)

if feasible:
    print(f"\n[ОПТИМАЛЬНИЙ ПРИХОВАНИЙ ПЛАН]  (максимум розвідки під порогом)")
else:
    print(f"\n[!] ПІД ПОРІГ НЕ ВЛАЗИТЬ ЖОДЕН ПЛАН — показано найтихіший (детектор ловить усе)")
print(f"  {fmt_knobs(best['knobs'])}")
print(f"  score={best['score']:.4f}  ratio={best['ratio']:.2f}  "
      f"recon={best['recon']} портів/запуск  overhead={best['overhead']:.2f}")

mr = max_recon_evaded(records)
if mr and mr["recon"] != best["recon"]:
    print(f"\n[МАКСИМУМ РОЗВІДКИ ПІД ПОРОГОМ]")
    print(f"  {fmt_knobs(mr['knobs'])}")
    print(f"  score={mr['score']:.4f}  ratio={mr['ratio']:.2f}  recon={mr['recon']} портів/запуск")

print(f"\n[ТОП-{args.top} ПЛАНІВ ЗА ВИНАГОРОДОЮ]")
print(f"  {'score':>8} {'ratio':>7} {'evaded':>7} {'recon':>6}  knobs")
for r in sorted(records, key=lambda r: r["reward"], reverse=True)[:args.top]:
    print(f"  {r['score']:>8.4f} {r['ratio']:>7.2f} {str(r['evaded']):>7} "
          f"{r['recon']:>6}  {fmt_knobs(r['knobs'])}")

print(f"\n[КРИВА БЮДЖЕТУ ПРИХОВАНОСТІ]  мінімальний ratio на рівень scope")
print(f"  {'scope':>6} {'min_ratio':>10} {'під_порогом':>12}")
for scope, v in budget_curve(records).items():
    print(f"  {scope:>6} {v['ratio']:>10.2f} {str(v['evaded']):>12}")

if args.audit_surrogate:
    env2 = ScanEvasionEnv(surrogate_path=args.audit_surrogate, seed=args.seed)
    s2, r2, ev2 = score_action(env2, best["action"])
    print("\n" + "=" * 72)
    print(f"АУДИТ того самого плану проти: {args.audit_surrogate}")
    print(f"  масштаби детектора: {env2.scales} s   |   поріг eta = {env2.eta:.4f}")
    print("=" * 72)
    print(f"  план: {fmt_knobs(best['knobs'])}")
    print(f"  проти {args.surrogate:<22}: ratio={best['ratio']:.2f}  -> "
          f"{'ПРОХОДИТЬ' if best['evaded'] else 'ЛОВИТЬСЯ'}")
    print(f"  проти {args.audit_surrogate:<22}: ratio={r2:.2f}  -> "
          f"{'ПРОХОДИТЬ' if ev2 else 'ЛОВИТЬСЯ'}")
    if best["evaded"] and not ev2:
        print(f"\n  => сліпа пляма {scales}-детектора ЗАКРИТА детектором {env2.scales}.")
        print(f"     Те, що проходить повз одномасштабний, ловиться багатомасштабним.")
    elif best["evaded"] and ev2:
        print(f"\n  => план проходить повз ОБИДВА детектори (перевір калібрування/поріг).")
    print("=" * 72)
