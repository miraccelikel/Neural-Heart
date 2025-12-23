import numpy as np

def training_data(N=100):
    """
    Generates a synthetic dataset for training a neural network
    to draw a parametric heart shape.

    Args:
        N (int): Number of data points to generate. Default is 100.

    Returns:
        x (numpy.ndarray): Input values reshaped to (1, N).
        y (numpy.ndarray): Target heart coordinates normalized to [0, 1].
    """
    # Create an array of N points between 0 and 1
    x = np.arange(0, 1, 1 / N)

    # Parametric heart equations
    # Scaling factor of 20 is used to maintain reasonable coordinate ranges
    y = np.array([
        16 * np.sin(2 * np.pi * x) ** 3,
        13 * np.cos(2 * np.pi * x)
        - 5 * np.cos(4 * np.pi * x)
        - 2 * np.cos(6 * np.pi * x)
        - np.cos(8 * np.pi * x)
    ]) / 20

    # Normalize target coordinates to [0, 1] for stable neural network training
    y = (y + 1) / 2

    # Reshape input to match the network's input layer (1, N)
    x = np.reshape(x, (1, N))

    return x, y