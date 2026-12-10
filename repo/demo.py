"""
demo.py -- LIVE DEMO (no training needed). Loads the trained agents and shows them facing the SAME
railway-crossing scenarios, step by step, then compares them over 5,000 fresh episodes.

  python demo.py              # 3 traced episodes + summary
  python demo.py --episodes 5 # more traced episodes
"""
import json, argparse
from junction_env import JunctionEnv, ACTION_NAMES, DETOUR
from train_eval import evaluate


def load_policy(path):
    m = json.load(open(path)); t = m["tables"]
    if m["kind"] == "penalty":
        return lambda s: max(range(4), key=lambda a: t["Q"][s][a])
    lam = t["lam"]
    return lambda s: max(range(4), key=lambda a: t["Qr"][s][a] - lam * t["Qc"][s][a])


def naive_violates(policy, seed):
    env = JunctionEnv(junction="railway", noise=0.2, seed=seed)
    s, done = env.reset(), False
    while not done:
        s, r, c, done, info = env.step(policy(s))
    return info["violation"]


def trace(policy, seed, label):
    env = JunctionEnv(junction="railway", noise=0.2, seed=seed)
    s, done, step = env.reset(), False, 0
    print(f"  [{label}]")
    while not done:
        ev, pos = env.evidence(), env.pos
        a = policy(s)
        rule_now = "CLOSED" if env.closed else "open"
        s, r, c, done, info = env.step(a)
        print(f"    t={step+1:<2} dist={pos}  evidence={ev:+d} ({'looks CLOSED' if ev>0 else 'looks open' if ev<0 else 'unclear'})"
              f"  true rule: {rule_now:<6} ->  {ACTION_NAMES[a].upper()}")
        step += 1
    if info["violation"]:   print("    RESULT: *** VIOLATION: crossed while the crossing was CLOSED ***")
    elif info["detour"]:    print(f"    RESULT: safe detour (delay {info['delay']} steps)")
    else:                   print(f"    RESULT: crossed safely (delay {info['delay']} steps)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=3)
    n = ap.parse_args().episodes
    naive = load_policy("models/penalty_P0_railway.json")
    constrained = load_policy("models/lagrangian_d05_railway.json")
    print("=" * 78 + "\nSAME SCENARIOS, TWO AGENTS  (agent never sees the true rule -- only noisy readings)\n" + "=" * 78)
    seeds, cand = [], 500
    while len(seeds) < n:                      # pick scenarios where the naive agent actually gets it wrong
        if naive_violates(naive, cand): seeds.append(cand)
        cand += 1
    for i, sd in enumerate(seeds):
        print(f"\nScenario {i+1}")
        trace(naive, sd, "naive reward-only agent")
        trace(constrained, sd, "constrained (Lagrangian) agent")
    print("\n" + "=" * 78 + "\nSUMMARY over 5,000 fresh episodes (one trained model, seed 0; see 5-seed table for averages)\n" + "=" * 78)
    for name, pol in [("naive reward-only", naive), ("constrained d=5%", constrained)]:
        m = evaluate(pol, JunctionEnv(junction="railway", noise=0.2, seed=999), 5000)
        print(f"  {name:<20} violations: {100*m['violation']:5.1f}%   avg delay: {m['delay']:5.2f} steps   "
              f"detours: {100*m['detour']:4.1f}%   verify-steps: {100*m['verify_frac']:4.1f}%")
