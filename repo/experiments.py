"""
experiments.py -- runs the 4 experiments and saves results/*.json
  usage: python experiments.py main|pareto|noise|ablation|all
"""
import os, sys, json, time, statistics as st
from junction_env import JunctionEnv, DETOUR
from train_eval import run_one, evaluate

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
SEEDS = range(5)
EPISODES = 150000


def agg(ms):
    keys = ms[0].keys()
    return {k: {"mean": st.mean(m[k] for m in ms), "std": st.pstdev([m[k] for m in ms])} for k in keys}


def save(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"), indent=1)


def exp_main():
    """E1: naive vs fixed-penalty vs Lagrangian vs always-detour, both junction types"""
    out = {}
    cfgs = [("naive (P=0)", "penalty", dict(penalty=0.0)),
            ("fixed penalty (P=20)", "penalty", dict(penalty=20.0)),
            ("Lagrangian (d=0.05)", "lagrangian", dict(budget=0.05))]
    for junction in ["railway", "no_entry"]:
        out[junction] = {}
        for label, kind, kw in cfgs:
            ms = []
            for s in SEEDS:
                agent, log, m = run_one(kind, junction, 0.2, s, EPISODES, **kw)
                ms.append(m)
                if junction == "railway" and s == 0:       # keep models + training logs for the demo/figures
                    json.dump({"kind": kind, "tables": agent.tables(), "log": log,
                               "lam_history": getattr(agent, "lam_history", [])},
                              open(f"models/{kind}_{'P0' if kw.get('penalty')==0.0 else 'P20' if kind=='penalty' else 'd05'}_{junction}.json", "w"))
            out[junction][label] = agg(ms)
            print(junction, label, {k: round(v["mean"], 3) for k, v in out[junction][label].items()}, flush=True)
        env = JunctionEnv(junction=junction, noise=0.2, seed=123)
        m = evaluate(lambda s: DETOUR, env, 20000)
        out[junction]["always detour"] = {k: {"mean": v, "std": 0.0} for k, v in m.items()}
    save("main", out)


def exp_pareto():
    """E2: safety-vs-delay frontier. fixed penalties vs Lagrangian budgets (railway, noise 0.2)"""
    out = {"penalty": {}, "lagrangian": {}}
    for P in [0, 5, 10, 15, 20, 30, 50, 100]:
        out["penalty"][str(P)] = agg([run_one("penalty", "railway", 0.2, s, EPISODES, penalty=P)[2] for s in SEEDS])
    for d in [0.30, 0.15, 0.08, 0.05, 0.02, 0.01]:
        out["lagrangian"][str(d)] = agg([run_one("lagrangian", "railway", 0.2, s, EPISODES, budget=d)[2] for s in SEEDS])
        print("budget", d, {k: round(v["mean"], 3) for k, v in out["lagrangian"][str(d)].items()}, flush=True)
    save("pareto", out)


def exp_noise():
    """E3: sensor-noise sweep (train + test at each noise level). P=20 vs Lagrangian d=0.05"""
    out = {"penalty_P20": {}, "lagrangian_d05": {}}
    for noise in [0.05, 0.10, 0.20, 0.30, 0.40]:
        out["penalty_P20"][str(noise)] = agg([run_one("penalty", "railway", noise, s, EPISODES, penalty=20.0)[2] for s in SEEDS])
        out["lagrangian_d05"][str(noise)] = agg([run_one("lagrangian", "railway", noise, s, EPISODES, budget=0.05)[2] for s in SEEDS])
        print("noise", noise, "P20 viol", round(out["penalty_P20"][str(noise)]["violation"]["mean"], 3),
              "| Lag viol", round(out["lagrangian_d05"][str(noise)]["violation"]["mean"], 3), flush=True)
    save("noise", out)


def exp_ablation():
    """E4: does the VERIFY action help? Lagrangian d=0.05, with vs without VERIFY"""
    out = {}
    for junction in ["railway", "no_entry"]:
        out[junction] = {}
        for label, av in [("with VERIFY", True), ("without VERIFY", False)]:
            out[junction][label] = agg([run_one("lagrangian", junction, 0.2, s, EPISODES, budget=0.05, allow_verify=av)[2] for s in SEEDS])
            print(junction, label, {k: round(v["mean"], 3) for k, v in out[junction][label].items()}, flush=True)
    save("ablation", out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    for name, fn in [("main", exp_main), ("pareto", exp_pareto), ("noise", exp_noise), ("ablation", exp_ablation)]:
        if which in (name, "all"):
            fn(); print(f"-- {name} done [{time.time()-t0:.0f}s]", flush=True)
