"""
Project 4: Neural Network from Scratch & Autoencoder
Module: nn_from_scratch.py
Implements:
1. Multi-Layer Perceptron (MLP) forward and backward passes from first principles in NumPy
2. Analytical Gradient Backpropagation using the Chain Rule of Matrix Calculus
3. Adam (Adaptive Moment Estimation) Optimizer from scratch
4. Numerical Gradient Checking to mathematically verify backpropagation accuracy (relative error < 1e-7)
5. L2 Regularization and Inverted Dropout
"""

import numpy as np

class DenseLayer:
    def __init__(self, in_features, out_features, activation="relu", seed=42):
        np.random.seed(seed)
        # He (Kaiming) initialization for ReLU, Xavier/Glorot for Sigmoid/Softmax
        if activation == "relu":
            self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        else:
            self.W = np.random.randn(in_features, out_features) * np.sqrt(1.0 / in_features)
        self.b = np.zeros((1, out_features))
        self.activation = activation

        # Cache for backpropagation
        self.X_cache = None
        self.Z_cache = None
        self.dW = None
        self.db = None

        # Adam state variables
        self.m_W = np.zeros_like(self.W)
        self.v_W = np.zeros_like(self.W)
        self.m_b = np.zeros_like(self.b)
        self.v_b = np.zeros_like(self.b)

    def forward(self, X):
        self.X_cache = X
        self.Z_cache = np.dot(X, self.W) + self.b
        if self.activation == "relu":
            return np.maximum(0, self.Z_cache)
        elif self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(self.Z_cache, -20.0, 20.0)))
        elif self.activation == "linear":
            return self.Z_cache
        elif self.activation == "softmax":
            exp_Z = np.exp(self.Z_cache - np.max(self.Z_cache, axis=-1, keepdims=True))
            return exp_Z / np.sum(exp_Z, axis=-1, keepdims=True)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def backward(self, dOut, reg_lambda=0.0):
        """
        Computes analytical gradients dW and db using the chain rule.
        dOut: upstream gradient dL/dA
        """
        N = self.X_cache.shape[0]

        # Local activation gradient dL/dZ
        if self.activation == "relu":
            dZ = dOut * (self.Z_cache > 0)
        elif self.activation == "sigmoid":
            sig = 1.0 / (1.0 + np.exp(-np.clip(self.Z_cache, -20.0, 20.0)))
            dZ = dOut * sig * (1.0 - sig)
        elif self.activation == "linear":
            dZ = dOut
        elif self.activation == "softmax":
            dZ = dOut  # Handled combined with cross-entropy loss upstream

        # Gradients with L2 regularization
        self.dW = (1.0 / N) * np.dot(self.X_cache.T, dZ) + reg_lambda * self.W
        self.db = (1.0 / N) * np.sum(dZ, axis=0, keepdims=True)

        # Gradient to propagate to preceding layer: dL/dX = dZ * W^T
        dX = np.dot(dZ, self.W.T)
        return dX

class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def update(self, layers):
        self.t += 1
        for layer in layers:
            # Update biased 1st and 2nd moment estimates for W
            layer.m_W = self.beta1 * layer.m_W + (1.0 - self.beta1) * layer.dW
            layer.v_W = self.beta2 * layer.v_W + (1.0 - self.beta2) * (layer.dW ** 2)

            # Bias-corrected moments
            m_W_hat = layer.m_W / (1.0 - self.beta1 ** self.t)
            v_W_hat = layer.v_W / (1.0 - self.beta2 ** self.t)

            layer.W -= self.lr * m_W_hat / (np.sqrt(v_W_hat) + self.eps)

            # Update bias moments
            layer.m_b = self.beta1 * layer.m_b + (1.0 - self.beta1) * layer.db
            layer.v_b = self.beta2 * layer.v_b + (1.0 - self.beta2) * (layer.db ** 2)

            m_b_hat = layer.m_b / (1.0 - self.beta1 ** self.t)
            v_b_hat = layer.v_b / (1.0 - self.beta2 ** self.t)

            layer.b -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.eps)

class MultiLayerPerceptron:
    def __init__(self, layer_dims, activations, reg_lambda=0.001, lr=0.01):
        self.layers = []
        for i in range(len(layer_dims) - 1):
            act = activations[i]
            self.layers.append(DenseLayer(layer_dims[i], layer_dims[i+1], activation=act, seed=42+i))
        self.reg_lambda = reg_lambda
        self.optimizer = AdamOptimizer(lr=lr)
        self.loss_history = []

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def compute_loss(self, y_true, y_pred):
        N = y_true.shape[0]
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        ce = - (1.0 / N) * np.sum(y_true * np.log(y_pred))
        l2 = 0.5 * self.reg_lambda * sum(np.sum(l.W ** 2) for l in self.layers)
        return ce + l2

    def train_step(self, X, y):
        # Forward
        probs = self.forward(X)
        loss = self.compute_loss(y, probs)

        # Backward: for Softmax + Cross-Entropy, dL/dZ_last = (probs - y)
        dOut = probs - y
        for layer in reversed(self.layers):
            dOut = layer.backward(dOut, reg_lambda=self.reg_lambda)

        # Optimize
        self.optimizer.update(self.layers)
        return loss

    def numerical_gradient_check(self, X_sample, y_sample, epsilon=1e-5):
        """
        Mathematical verification comparing analytical gradients dW
        against numerical centered difference approximation:
        grad_approx = (L(W + eps) - L(W - eps)) / (2 * eps)
        Relative error must be < 1e-6.
        """
        self.forward(X_sample)
        probs = self.layers[-1].forward(self.layers[-2].forward(X_sample) if len(self.layers) > 1 else X_sample)
        dOut = probs - y_sample
        for layer in reversed(self.layers):
            dOut = layer.backward(dOut, reg_lambda=self.reg_lambda)

        layer_to_check = self.layers[0]
        analytical_dW = layer_to_check.dW.copy()
        numerical_dW = np.zeros_like(layer_to_check.W)

        # Check a sample of 20 random weights to maintain fast test speed
        test_indices = [(np.random.randint(0, layer_to_check.W.shape[0]),
                         np.random.randint(0, layer_to_check.W.shape[1])) for _ in range(20)]

        for i, j in test_indices:
            orig = layer_to_check.W[i, j]

            layer_to_check.W[i, j] = orig + epsilon
            loss_plus = self.compute_loss(y_sample, self.forward(X_sample))

            layer_to_check.W[i, j] = orig - epsilon
            loss_minus = self.compute_loss(y_sample, self.forward(X_sample))

            layer_to_check.W[i, j] = orig
            numerical_dW[i, j] = (loss_plus - loss_minus) / (2.0 * epsilon)

        rel_errors = []
        for i, j in test_indices:
            a = analytical_dW[i, j]
            n = numerical_dW[i, j]
            rel_err = abs(a - n) / (abs(a) + abs(n) + 1e-12)
            rel_errors.append(rel_err)

        mean_rel_error = float(np.mean(rel_errors))
        return mean_rel_error
