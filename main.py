import numpy as np

from src.processes import GBM
from src.options import *
from src.simulators import MonteCarloSimulation, AmericanStyleMonteCarlo
from src.plotting import *


def main(S0, sigma, r, T, nSteps, nPaths, seed=None, option=EuropeanCall):
    process = GBM(sigma, r, seed)

    if hasattr(option, "exerciseStyle") and option.exerciseStyle == "american":
        monteCarlo = AmericanStyleMonteCarlo(
            process, r, T, nSteps, nPaths, seed)

        discounted, paths, cashFlows = monteCarlo.price(S0, option)
    else:
        monteCarlo = MonteCarloSimulation(process, r, T, nSteps, nPaths, seed)

        discounted, paths = monteCarlo.price(S0, option)

    price = np.mean(discounted)
    SE = np.std(discounted) / np.sqrt(nPaths)

    print(f"Estimated risk-neutral price: ${price:.4f}")
    print(f"Standard Error: {SE:.4f}")
    print(f"95% CI: ({price - 1.96 * SE:.4f}, {price + 1.96 * SE:.4f})")

    if hasattr(option, "exerciseStyle") and option.exerciseStyle == "american":
        showAmericanSimulationResults(
            paths, discounted, cashFlows, option, r, price, T)
    else:
        showSimulationResults(paths, discounted, option, r, price)


if __name__ == "__main__":
    derivative = AmericanCall(190)

    # asset parameters
    DTE = 23  # trading days
    S0 = 183.61
    sigma = 0.31
    r = 0.0435
    T = DTE/252.0
    nSteps = DTE
    nPaths = 100000
    seed = None

    main(S0, sigma, r, T, nSteps, nPaths, seed, derivative)
