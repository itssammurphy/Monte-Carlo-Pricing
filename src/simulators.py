import numpy as np
from .utils import discount


class MonteCarloSimulation:
    def __init__(self, process, r, T, nSteps, nPaths, seed=None):
        self.process = process
        self.r = r
        self.T = T
        self.nSteps = nSteps
        self.nPaths = nPaths
        self.seed = seed

    def price(self, S0, option):
        # path sampling
        paths = self.process.genPaths(S0, self.T, self.nSteps, self.nPaths)

        # calculate payoffs
        payoffs = option.payoff(paths)

        discounted = discount(payoffs, self.r, self.T)
        return discounted, paths
