import numpy as np


class EuropeanCall:
    def __init__(self, K):
        self.K = K

    def payoff(self, paths):
        S_T = paths[:, -1]
        return np.maximum(S_T - self.K, 0)


class EuropeanPut:
    def __init__(self, K):
        self.K = K

    def payoff(self, paths):
        S_T = paths[:, -1]
        return np.maximum(self.K - S_T, 0)


class AmericanCall:
    def __init__(self, K):
        self.K = K
        self.exerciseStyle = "american"

    def immediatePayoff(self, S):
        return np.maximum(S - self.K, 0)


class AmericanPut:
    def __init__(self, K):
        self.K = K
        self.exerciseStyle = "american"

    def immediatePayoff(self, S):
        return np.maximum(self.K - S, 0)


class CashOrNothingBinaryCall:
    def __init__(self, K, payout):
        """Pays `payout` if S_T > K, else 0"""
        self.K = K
        self.payout = payout

    def payoff(self, paths):
        S_T = paths[:, -1]
        return (S_T > self.K) * self.payout


class CashOrNothingBinaryPut:
    def __init__(self, K, payout):
        """pays `payout` if S_T < K, else 0"""
        self.K = K
        self.payout = payout

    def payoff(self, paths):
        S_T = paths[:, -1]
        return (S_T < self.K) * self.payout


class UpAndOutBarrierCall:
    def __init__(self, K, B):
        """If the path ever reaches or exceeds B the payoff is 0, otherwise
        payoff = max(S_T - K, 0)
        """
        self.K = K
        self.B = B

    def payoff(self, paths):
        # barrier option active if any spot >= B
        aboveBarrier = (paths >= self.B).any(axis=1)
        vanillaPayoff = np.maximum(paths[:, -1] - self.K, 0)
        return np.where(aboveBarrier, 0, vanillaPayoff)


class UpAndInBarrierCall:
    def __init__(self, K, B):
        """If path ever >= B it pays vanilla payoff, else 0"""
        self.K = K
        self.B = B

    def payoff(self, paths):
        aboveBarrier = (paths >= self.B).any(axis=1)
        vanillaPayoff = np.maximum(paths[:, -1] - self.K, 0)
        return np.where(aboveBarrier, vanillaPayoff, 0)


class DownAndOutBarrierPut:
    def __init__(self, K, B):
        """if path ever <= B the option is 0 else vanilla payoff"""
        self.K = K
        self.B = B

    def payoff(self, paths):
        belowBarrier = (paths <= self.B).any(axis=1)
        vanillaPayoff = np.maximum(self.K - paths[:, -1], 0)
        return np.where(belowBarrier, 0, vanillaPayoff)


class DownAndInBarrierPut:
    def __init__(self, K, B):
        """If the path ever <= B the payoff is that of the vanilla put, else 0"""
        self.K = K
        self.B = B

    def payoff(self, paths):
        # barrier option active if any spot <= B
        belowBarrier = (paths <= self.B).any(axis=1)
        vanillaPayoff = np.maximum(self.K - paths[:, -1], 0)
        return np.where(belowBarrier, vanillaPayoff, 0)
