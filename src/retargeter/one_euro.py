"""One Euro filter (Casiez et al., CHI 2012) for the commanded joint angles: an exponential low-pass whose cutoff rises
with the speed of the signal, so a still hand is smoothed strongly (no jitter) and a fast motion passes with little lag.

    cutoff = min_cutoff + beta * |filtered derivative|     (Hz; derivative in units per second, e.g. deg/s)
"""

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        """Filter the value x (array) measured at time t (s); returns the filtered value."""
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x.copy()
        dt = t - self.t
        if dt <= 0.0:
            return self.x.copy()
        self.t = t
        a_d = _alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1.0 - a_d) * self.dx
        a = _alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = a * x + (1.0 - a) * self.x
        return self.x.copy()
