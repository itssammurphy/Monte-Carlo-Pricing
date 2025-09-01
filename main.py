import numpy as np

from src.processes import GBM
from src.options import *
from src.simulators import MonteCarloSimulation
from src.plotting import *


def main(S0, mu, sigma, r, T, nSteps, nPaths, seed=None, option=EuropeanCall):
    process = GBM(mu, sigma, r, seed)
    monteCarlo = MonteCarloSimulation(process, r, T, nSteps, nPaths, seed)

    discounted, paths = monteCarlo.price(S0, option)

    print(f"Estimated price: ${np.mean(discounted):.3f}")

    showSimulationResults(paths, discounted, option, r)


if __name__ == "__main__":
    derivative = UpAndInBarrierCall(100, 120)

    # asset parameters
    S0 = 100
    mu = 0
    sigma = 0.2
    r = 0.0435
    T = 1.0
    nSteps = 365
    nPaths = 10000
    seed = None

    main(S0, mu, sigma, r, T, nSteps, nPaths, seed, derivative)
