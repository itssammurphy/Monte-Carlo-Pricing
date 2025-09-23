from matplotlib import transforms
import numpy as np
import matplotlib.pyplot as plt


def showSimulationResults(paths, discounted, option, r, price, nShow=50):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # paths
    for i in range(min(nShow, paths.shape[0])):
        ax[0].plot(paths[i], alpha=0.5)

    # strike price line
    trans = transforms.blended_transform_factory(
        ax[0].get_yticklabels()[0].get_transform(), ax[0].transData)

    ax[0].text(0, option.K, "{:.0f}".format(option.K), color="forestgreen", transform=trans,
               ha="right", va="center", weight="bold")
    ax[0].axhline(option.K, color="forestgreen", linestyle="-")
    ax[0].set_title("GBM Paths")
    ax[0].set_xlabel("time step")
    ax[0].set_ylabel("price")

    # discounted payoff histogram
    ax[1].hist(discounted, bins=50, color="skyblue", edgecolor="black")
    ax[1].set_title("Discounted Payoffs")
    ax[1].set_xlabel("discounted payoff")
    ax[1].set_ylabel("freq")

    fig.suptitle(
        f"Monte Carlo Simulation Results - Price: ${price:.3f}", fontsize=12)
    plt.tight_layout()
    plt.show()


def showAmericanSimulationResults(paths, discounted, cashFlows, option, r, price, T, nShow=50):

    nSteps = paths.shape[1]
    timeGrid = np.linspace(0, T, nSteps)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    # exercise points on paths
    for i in range(min(nShow, paths.shape[0])):
        ax[0].plot(timeGrid,  paths[i], alpha=0.5)
        exerciseTimes = np.where(cashFlows[i, :] > 0)[0]

        if len(exerciseTimes) > 0:
            ax[0].scatter(timeGrid[exerciseTimes], paths[i, exerciseTimes[0]],
                          color="red", s=30, zorder=5)

    ax[0].axhline(option.K, color="forestgreen", linestyle="-")
    ax[0].set_title("Underlying paths with Points of Exercise")
    ax[0].set_xlabel("time step")
    ax[0].set_ylabel("price")

    # discounted payoff histogram
    ax[1].hist(discounted, bins=50, color="skyblue", edgecolor="black")
    ax[1].axvline(np.mean(discounted), color="red", linestyle="-")
    ax[1].set_title("Discounted option payoffs")
    ax[1].set_xlabel("discounted payoff")
    ax[1].set_ylabel("freq")

    # exercise time distribution
    exerciseTimes = []
    for i in range(paths.shape[0]):
        times = np.where(cashFlows[i, :] > 0)[0]
        if len(times) > 0:
            exerciseTimes.append(times[0] * (T / paths.shape[1]))

    ax[2].hist(exerciseTimes, bins=20, color="pink", edgecolor="black")
    ax[2].set_title("exercise time distribution")
    ax[2].set_xlabel("exercise time (yr)")
    ax[2].set_ylabel("freq")

    fig.suptitle(
        f"American Option Monte Carlo Results - Price: ${price:.4f}", fontsize=12)
    plt.tight_layout()
    plt.show()
