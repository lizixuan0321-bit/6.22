import numpy as np


class Meter:
    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sum_sq = 0.0

    def update(self, x):
        self.n += 1
        self.sum += x
        self.sum_sq += x * x

    def avg(self):
        if self.n == 0:
            return 0.0
        return self.sum / self.n

    def confidence_interval(self):
        """Approximate 95% CI as 1.96 * standard error of the mean over episodes."""
        if self.n < 2:
            return 0.0
        var = max(self.sum_sq / self.n - (self.sum / self.n) ** 2, 0.0)
        std = np.sqrt(var)
        return 1.96 * std / np.sqrt(self.n)
