import numpy as np


class GBM:
    def __init__(self, sigma=0.2, r=0.05, seed=None):
        """Simulates asset prices with Geometric Brownian Motion
        Risk-neutral assumption

        dS_t = r S_t dt + sigma S_t dW_t
        """
        self.sigma = sigma
        self.r = r
        self.rng = np.random.default_rng(seed)

    def genPaths(self, S0, T, nSteps, nPaths):
        dt = T / nSteps

        paths = np.zeros((nPaths, nSteps+1))
        paths[:, 0] = S0

        # random shocks
        Z = self.rng.standard_normal(size=(nPaths, nSteps))

        # iteratively generate paths using analytical soln to GBM SDE
        for t in range(1, nSteps + 1):
            paths[:, t] = (
                paths[:, t-1] *
                np.exp((self.r - 0.5 * self.sigma**2) * dt +
                       self.sigma * np.sqrt(dt) * Z[:, t-1])
            )

        return paths
