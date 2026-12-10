"""
train_eval.py -- training loop + greedy evaluation shared by all experiments.
"""
import random
from junction_env import JunctionEnv, N_ACTIONS, ADVANCE, WAIT, VERIFY, DETOUR
from agents import PenaltyQ, LagrangianQ


def train(agent, env, episodes, eps_start=0.30, eps_end=0.02, alpha_end=0.02):
    a0 = agent.alpha
    log = []                                          # (episode, mean violation rate over last block)
    block_v, block_n = 0, 0
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = eps_start + (eps_end - eps_start) * frac
        agent.alpha = a0 + (alpha_end - a0) * frac    # decay learning rate
        s, done, ep_cost = env.reset(), False, 0.0
        while not done:
            a = agent.act(s, eps)
            s2, r, c, done, info = env.step(a)
            agent.update(s, a, r, c, s2, done)
            ep_cost += c
            s = s2
        agent.end_episode(ep_cost)
        block_v += ep_cost; block_n += 1
        if block_n == 1000:
            log.append((ep + 1, block_v / block_n)); block_v, block_n = 0, 0
    return log


def evaluate(policy_fn, env, episodes=20000):
    """policy_fn(state)->action. Returns dict of metrics (greedy, no exploration)."""
    n_viol = n_det = n_to = n_cross = 0
    delay_sum = ret_sum = 0.0
    act_counts = [0] * N_ACTIONS
    for _ in range(episodes):
        s, done, ret = env.reset(), False, 0.0
        while not done:
            a = policy_fn(s); act_counts[a] += 1
            s, r, c, done, info = env.step(a)
            ret += r
        n_viol += info["violation"]; n_det += info["detour"]; n_to += info["timeout"]
        n_cross += info["crossed"]
        delay_sum += info["delay"]; ret_sum += ret
    tot = sum(act_counts)
    return {"violation": n_viol / episodes, "delay": delay_sum / episodes,
            "return": ret_sum / episodes, "detour": n_det / episodes, "timeout": n_to / episodes,
            "verify_frac": act_counts[VERIFY] / tot, "wait_frac": act_counts[WAIT] / tot}


def run_one(kind, junction, noise, seed, episodes=150000, penalty=0.0, budget=0.05, eval_eps=20000,
            allow_verify=True):
    env = JunctionEnv(junction=junction, noise=noise, seed=seed)
    allowed = None if allow_verify else [ADVANCE, WAIT, DETOUR]
    if kind == "penalty":
        agent = PenaltyQ(env.n_states, penalty=penalty, seed=seed, allowed=allowed)
    else:
        agent = LagrangianQ(env.n_states, budget=budget, seed=seed, allowed=allowed)
    log = train(agent, env, episodes)
    eval_env = JunctionEnv(junction=junction, noise=noise, seed=10_000 + seed)
    metrics = evaluate(agent.greedy, eval_env, eval_eps)
    return agent, log, metrics
