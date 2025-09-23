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
        # generate paths for asset underlying
        paths = self.process.genPaths(S0, self.T, self.nSteps, self.nPaths)

        # matrix of cash flows
        cashFlows = np.zeros_like(paths)
        cashFlows[:, -1] = option.immediatePayoff(paths[:, -1])

        # work backwards through time using the Longstaff-Schwartz algorithm
        for t in range(self.nSteps - 1, 0, -1):
            # get the current underlying price
            S_t = paths[:, t]
            immediateExerciseVal = option.immediatePayoff(S_t)

            # only consider ITM options as early exercisable
            ITM = immediateExerciseVal > 0
            itmIndices = np.where(ITM)[0]

            if len(itmIndices) == 0:
                continue  # none in the money

            continuationVals = np.zeros(len(itmIndices))

            for i, pathIndex in enumerate(itmIndices):
                futureVal = 0.0

                # sum all the future discounted cash flows
                for tFuture in range(t + 1, self.nSteps + 1):
                    if cashFlows[pathIndex, tFuture] > 0:
                        timeToFuture = (tFuture - t) * self.dt

                        futureVal += discount(
                            cashFlows[pathIndex, tFuture], self.r, timeToFuture
                        )

                continuationVals[i] = futureVal

            # regress
            S_itm = S_t[itmIndices]
            intrinsicValue = np.maximum(S_itm - option.K, 0)

            X = np.column_stack([
                np.ones_like(S_itm),
                S_itm / option.K,
                S_itm,
                S_itm**2,
                intrinsicValue,
                intrinsicValue**2
            ])

            nonConstCols = ~np.all(X == X[0, :], axis=0)
            X = X[:, nonConstCols]

            if X.shape[1] > 0 and len(S_itm) >= 5:
                model = LinearRegression()
                model.fit(X, continuationVals)
                predictedContinuation = model.predict(X)

                for j, pathIndex in enumerate(itmIndices):
                    if immediateExerciseVal[pathIndex] > predictedContinuation[j]:
                        # exercise this option now
                        cashFlows[pathIndex, t+1:] = 0.0
                        cashFlows[pathIndex,
                                  t] = immediateExerciseVal[pathIndex]

            else:
                for j, pathIndex in enumerate(itmIndices):
                    if immediateExerciseVal[pathIndex] > continuationVals[j]:
                        cashFlows[pathIndex, t+1:] = 0.0
                        cashFlows[pathIndex,
                                  t] = immediateExerciseVal[pathIndex]

        # calculate the value of the options
        optionValues = np.zeros(self.nPaths)
        for i in range(self.nPaths):
            exerciseTimes = np.where(cashFlows[i, :] > 0)[0]

            if len(exerciseTimes) > 0:
                firstExercise = exerciseTimes[0]
                tte = firstExercise * self.dt
                optionValues[i] = discount(
                    cashFlows[i, firstExercise], self.r, tte
                )
            else:
                optionValues[i] = 0.0
        return optionValues, paths, cashFlows
