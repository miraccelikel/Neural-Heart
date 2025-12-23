import numpy as np
from activations import sigma, d_sigma


class HeartNN:
    """
    A Neural Network implementation specifically tuned for parametric pattern generation.
    Features: Adam Optimizer, He Initialization, and Dynamic Backpropagation.
    """

    def __init__(self, layers=[1, 16, 16, 2]):
        self.layers = layers

        # He Initialization: Critical for getting learning progress started immediately
        self.weights = [np.random.randn(layers[i + 1], layers[i]) * np.sqrt(2 / layers[i])
                        for i in range(len(layers) - 1)]
        self.biases = [np.zeros((layers[i + 1], 1)) for i in range(len(layers) - 1)]

        # Adam Optimizer Parameters
        self.m_w = [np.zeros_like(w) for w in self.weights]  # First moment for weights
        self.v_w = [np.zeros_like(w) for w in self.weights]  # Second moment for weights
        self.m_b = [np.zeros_like(b) for b in self.biases]  # First moment for biases
        self.v_b = [np.zeros_like(b) for b in self.biases]  # Second moment for biases
        self.t = 0  # Iteration counter for Adam bias correction

    def forward(self, a0):
        """
        Performs a forward pass through the network.
        Returns all activations and weighted inputs (zs) for backpropagation.
        """
        activations = [a0]
        zs = []
        for w, b in zip(self.weights, self.biases):
            z = np.dot(w, activations[-1]) + b
            zs.append(z)
            activations.append(sigma(z))
        return activations, zs

    def train_step(self, x, y, lr=0.005):
        """
        Executes a complete training iteration:
        Forward pass, gradient calculation, and Adam update.
        """
        # 1. Forward Pass
        activations, zs = self.forward(x)

        # 2. Loss Computation (Mean Squared Error)
        loss = np.mean(np.square(activations[-1] - y))

        # 3. Backpropagation (Gradient Calculation)
        m = x.shape[1]  # Batch size
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        # Output layer error (Initial delta)
        delta = 2 * (activations[-1] - y) * d_sigma(zs[-1])

        # Dynamic loop to calculate gradients regardless of layer count
        for l in range(len(self.weights) - 1, -1, -1):
            grads_w[l] = np.dot(delta, activations[l].T) / m
            grads_b[l] = np.sum(delta, axis=1, keepdims=True) / m

            # If not at the first layer, propagate the error backwards
            if l > 0:
                delta = np.dot(self.weights[l].T, delta) * d_sigma(zs[l - 1])

        # 4. Update parameters using Adam Optimizer
        self.apply_adam(grads_w, grads_b, lr)

        return loss

    def apply_adam(self, grads_w, grads_b, lr):
        """
        Updates weights and biases using the Adaptive Moment Estimation (Adam) optimizer.
        """
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for i in range(len(self.weights)):
            # Weight Update
            self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * grads_w[i]
            self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (grads_w[i] ** 2)
            mw_hat = self.m_w[i] / (1 - beta1 ** self.t)
            vw_hat = self.v_w[i] / (1 - beta2 ** self.t)
            self.weights[i] -= lr * mw_hat / (np.sqrt(vw_hat) + eps)

            # Bias Update
            self.m_b[i] = beta1 * self.m_b[i] + (1 - beta1) * grads_b[i]
            self.v_b[i] = beta2 * self.v_b[i] + (1 - beta2) * (grads_b[i] ** 2)
            mb_hat = self.m_b[i] / (1 - beta1 ** self.t)
            vb_hat = self.v_b[i] / (1 - beta2 ** self.t)
            self.biases[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)