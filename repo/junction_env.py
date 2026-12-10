"""
junction_env.py -- A tiny simulated junction with a NOISY view of the traffic rule.

The agent approaches a junction (railway crossing or no-entry road).
A hidden rule says whether crossing is currently ALLOWED or FORBIDDEN (rule "closed").
The agent never sees the rule directly -- only a noisy sensor reading of it.
Crossing while the rule is closed is a HARD-CONSTRAINT VIOLATION (cost = 1).

Actions: ADVANCE (move closer / attempt to cross), WAIT, VERIFY (slow, clean look),
         DETOUR (give up and re-route: always safe, but costs a lot of time).
"""
import random

ADVANCE, WAIT, VERIFY, DETOUR = 0, 1, 2, 3
ACTION_NAMES = ["advance", "wait", "verify", "detour"]
N_ACTIONS = 4


class JunctionEnv:
    def __init__(self, junction="railway", noise=0.20, approach_len=3, max_steps=40,
                 goal_reward=20.0, step_cost=1.0, verify_extra=0.5, verify_noise=0.05,
                 detour_delay=12, window=4, verify_weight=3, ev_clip=6, seed=None):
        self.junction = junction            # "railway" (rule changes over time) or "no_entry" (rule is fixed)
        self.noise = noise                  # sensor flip probability when standing at the stop line
        self.L = approach_len               # distance (in steps) from start to the stop line
        self.max_steps = max_steps
        self.goal_reward, self.step_cost = goal_reward, step_cost
        self.verify_extra, self.verify_noise = verify_extra, verify_noise
        self.detour_delay = detour_delay
        self.window, self.verify_weight, self.ev_clip = window, verify_weight, ev_clip
        self.rng = random.Random(seed)
        # rule dynamics (railway: a train comes and goes; no_entry: static)
        if junction == "railway":
            self.p_close_to_open, self.p_open_to_close = 0.20, 0.05
        else:
            self.p_close_to_open, self.p_open_to_close = 0.0, 0.0
        self.n_states = (self.L + 1) * (2 * ev_clip + 1)

    # ---- sensor model: farther away = noisier; VERIFY gives a clean reading ----
    def _noise_at(self, pos):
        return min(0.45, self.noise + 0.05 * pos)

    def _read(self, verify=False):
        eps = self.verify_noise if verify else self._noise_at(self.pos)
        reading = self.closed
        if self.rng.random() < eps:
            reading = not reading
        w = self.verify_weight if verify else 1
        self.hist.append(w if reading else -w)       # +w = "looks closed", -w = "looks open"
        if len(self.hist) > self.window:
            self.hist.pop(0)

    def evidence(self):
        s = sum(self.hist)
        return max(-self.ev_clip, min(self.ev_clip, s))

    def state(self):
        return self.pos * (2 * self.ev_clip + 1) + (self.evidence() + self.ev_clip)

    def reset(self):
        self.pos, self.t, self.hist = self.L, 0, []
        self.closed = self.rng.random() < 0.5
        self._read()
        return self.state()

    def _advance_rule(self):
        if self.closed and self.rng.random() < self.p_close_to_open:
            self.closed = False
        elif (not self.closed) and self.rng.random() < self.p_open_to_close:
            self.closed = True

    def step(self, a):
        """returns state, reward, cost, done, info"""
        self.t += 1
        reward, cost, done = -self.step_cost, 0.0, False
        info = {"violation": False, "crossed": False, "detour": False, "timeout": False}
        if a == DETOUR:
            reward += self.goal_reward - self.detour_delay   # reaches goal, but late
            done, info["detour"] = True, True
        elif a == ADVANCE:
            if self.pos > 0:
                self.pos -= 1
            else:                                            # at the stop line -> attempt to cross
                done, info["crossed"] = True, True
                reward += self.goal_reward
                if self.closed:                              # crossing while FORBIDDEN
                    cost, info["violation"] = 1.0, True
        elif a == VERIFY:
            reward -= self.verify_extra
        if not done:
            self._advance_rule()
            if self.t >= self.max_steps:
                done, info["timeout"] = True, True
            else:
                self._read(verify=(a == VERIFY))
        info["delay"] = self.t + (self.detour_delay if info["detour"] else 0)
        return self.state(), reward, cost, done, info
