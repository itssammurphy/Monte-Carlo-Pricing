import numpy as np
import matplotlib.pyplot as plt


def showSimulationResults(paths, discounted, option, r, nShow=50, title="Monte Carlo Simulation Results"):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # paths
    for i in range(min(nShow, paths.shape[0])):
        ax[0].plot(paths[i])
    ax[0].set_title("GBM Paths")
    ax[0].set_xlabel("time step")
    ax[0].set_ylabel("price")

    # discounted payoff histogram
    ax[1].hist(discounted, bins=50, color="skyblue", edgecolor="black")
    ax[1].set_title("Discounted Payoffs")
    ax[1].set_xlabel("discounted payoff")
    ax[1].set_ylabel("freq")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.show()
