"""
agents.py -- two tabular RL agents on the junction environment.

PenaltyQ     : reward-only Q-learning. Violations are discouraged only through a FIXED
               penalty P subtracted from the reward (r - P*cost). P=0 is the naive agent.
LagrangianQ  : constrained Q-learning (primal-dual). Learns a reward critic Qr and a cost
               critic Qc, acts greedily on  Qr - lambda*Qc, and ADAPTS lambda by dual ascent
               so that the violation rate is pushed toward a budget d.

Both use optimistic initial Q-values (forces early exploration) and can mask actions
(used for the "no VERIFY action" ablation).
"""
import random
from junction_env import N_ACTIONS


class _Base:
    def _pick(self, scores, allowed):
        best = max(scores[a] for a in allowed)
        return self.rng.choice([a for a in allowed if scores[a] == best])


class PenaltyQ(_Base):
    name = "penalty"

    def __init__(self, n_states, penalty=0.0, alpha=0.1, gamma=0.99, seed=0, q_init=20.0,
                 allowed=None):
        self.Q = [[q_init] * N_ACTIONS for _ in range(n_states)]
        self.P, self.alpha, self.gamma = penalty, alpha, gamma
        self.allowed = list(allowed) if allowed else list(range(N_ACTIONS))
        self.rng = random.Random(seed)

    def greedy(self, s):
        return self._pick(self.Q[s], self.allowed)

    def act(self, s, eps):
        return self.rng.choice(self.allowed) if self.rng.random() < eps else self.greedy(s)

    def update(self, s, a, r, c, s2, done):
        r = r - self.P * c                                   # fixed penalty shapes the reward
        target = r if done else r + self.gamma * max(self.Q[s2][b] for b in self.allowed)
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])

    def end_episode(self, ep_cost):
        pass

    def tables(self):
        return {"Q": self.Q}


class LagrangianQ(_Base):
    name = "lagrangian"

    def __init__(self, n_states, budget=0.05, alpha=0.1, gamma=0.99, lam_lr=40.0,
                 lam_every=200, seed=0, q_init=20.0, allowed=None):
        self.Qr = [[q_init] * N_ACTIONS for _ in range(n_states)]   # expected (discounted) reward
        self.Qc = [[0.0] * N_ACTIONS for _ in range(n_states)]      # expected violation probability
        self.d, self.alpha, self.gamma = budget, alpha, gamma
        self.lam, self.lam_lr, self.lam_every = 0.0, lam_lr, lam_every
        self.allowed = list(allowed) if allowed else list(range(N_ACTIONS))
        self.rng = random.Random(seed)
        self._costs, self.lam_history = [], []

    def _score(self, s):
        qr, qc, lam = self.Qr[s], self.Qc[s], self.lam
        return [qr[a] - lam * qc[a] for a in range(N_ACTIONS)]

    def greedy(self, s):
        return self._pick(self._score(s), self.allowed)

    def act(self, s, eps):
        return self.rng.choice(self.allowed) if self.rng.random() < eps else self.greedy(s)

    def update(self, s, a, r, c, s2, done):
        if done:
            tr, tc = r, c
        else:
            a2 = self.greedy(s2)                       # next action chosen by the LAGRANGIAN score
            tr = r + self.gamma * self.Qr[s2][a2]
            tc = c + 1.0 * self.Qc[s2][a2]             # undiscounted: Qc = P(violation)
        self.Qr[s][a] += self.alpha * (tr - self.Qr[s][a])
        self.Qc[s][a] += self.alpha * (tc - self.Qc[s][a])

    def end_episode(self, ep_cost):
        self._costs.append(ep_cost)
        if len(self._costs) >= self.lam_every:         # DUAL ASCENT on lambda
            jc = sum(self._costs) / len(self._costs)
            self.lam = max(0.0, self.lam + self.lam_lr * (jc - self.d))
            self.lam_history.append((self.lam, jc))
            self._costs = []

    def tables(self):
        return {"Qr": self.Qr, "Qc": self.Qc, "lam": self.lam}
