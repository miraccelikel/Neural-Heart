import numpy as np

def sigma(z):
    """
    Sigmoid activation function.
    Maps any input value to a range between 0 and 1.
    """
    # Using np.clip can be added here if you encounter overflow errors,
    # but the standard version is as follows:
    return 1 / (1 + np.exp(-z))

def d_sigma(z):
    """
    Derivative of the Sigmoid activation function.
    Used during backpropagation to calculate gradients.
    """
    s = sigma(z)
    return s * (1 - s)