import numpy as np
from sklearn.linear_model import LinearRegression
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


class AmericanStyleMonteCarlo(MonteCarloSimulation):
    def __init__(self, process, r, T, nSteps, nPaths, seed=None):
        super().__init__(process, r, T, nSteps, nPaths, seed)
        self.dt = T / nSteps

    def price(self, S0, option):
        # generate the paths
        paths = self.process.genPaths(S0, self.T, self.nSteps, self.nPaths)

        # cash flow matrix
        cashFlows = np.zeros_like(paths)
        cashFlows[:, -1] = option.immediatePayoff(paths[:, -1])

        for t in range(self.nSteps - 1, 0, -1):
            inTheMoneyMask = option.immediatePayoff(paths[:, t]) > 0
            inTheMoneyPaths = paths[inTheMoneyMask, t]
            inTheMoneyCashFlows = cashFlows[inTheMoneyMask, t+1:]

            if len(inTheMoneyPaths) > 0:
                # discount the future cash flow
                futureVals = np.zeros(len(inTheMoneyPaths))
                for i in range(len(inTheMoneyPaths)):
                    futureVals[i] = np.sum([
                        discount(cashFlow, self.r, (s - t) * self.dt) for s, cashFlow in enumerate(inTheMoneyCashFlows[i], start=t+1) if cashFlow > 0
                    ])

                X = inTheMoneyPaths.reshape(-1, 1)
                y = futureVals

                # regress to find value of continuation as a function of spot price
                X_basis = np.column_stack([
                    inTheMoneyPaths,
                    inTheMoneyPaths**2,
                    inTheMoneyPaths**3
                ])
                model = LinearRegression()
                model.fit(X_basis, y)
                continueValues = model.predict(X_basis)

                immediateExerciseValue = option.immediatePayoff(inTheMoneyPaths)
                exerciseMask = immediateExerciseValue > continueValues

                # update our cash flows
                for i, index in enumerate(np.where(inTheMoneyMask)[0]):
                    if exerciseMask[i]:
                        # no future cash flow if exercised
                        cashFlows[index, t:] = 0
                        cashFlows[index, t] = immediateExerciseValue[i]

        optionValues = np.zeros(self.nPaths)
        for i in range(self.nPaths):
            exerciseTimes = np.where(cashFlows[i, :] > 0)[0]
            if len(exerciseTimes) > 0:
                firstExercise = exerciseTimes[0]
                optionValues[i] = discount(
                    cashFlows[i, firstExercise], self.r, firstExercise * self.dt)

        return optionValues, paths, cashFlows
