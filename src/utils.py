import numpy as np


def discount(values, r, T):
    return values * np.exp(-r * T)
