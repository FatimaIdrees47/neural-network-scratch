"""
Project 4: Neural Network from Scratch & Autoencoder
Module: autoencoder.py
Implements:
1. Deep Autoencoder architecture: Encoder -> Latent Bottleneck -> Decoder
2. Image Denoising (Noisy input -> Reconstructed clean image)
3. Anomaly Detection based on Reconstruction Error Thresholding
"""

import numpy as np

class DenoisingAutoencoder:
    """
    Architecture:
    Input (64-dim) -> Encoder Dense(32, ReLU) -> Bottleneck Dense(12, Linear)
                   -> Decoder Dense(32, ReLU) -> Reconstruction Dense(64, Sigmoid)
    """
    def __init__(self, input_dim=64, hidden_dim=32, latent_dim=12, lr=0.01, seed=42):
        np.random.seed(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.lr = lr

        # Encoder weights
        self.W_enc1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b_enc1 = np.zeros((1, hidden_dim))
        self.W_enc2 = np.random.randn(hidden_dim, latent_dim) * np.sqrt(2.0 / hidden_dim)
        self.b_enc2 = np.zeros((1, latent_dim))

        # Decoder weights
        self.W_dec1 = np.random.randn(latent_dim, hidden_dim) * np.sqrt(2.0 / latent_dim)
        self.b_dec1 = np.zeros((1, hidden_dim))
        self.W_dec2 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / hidden_dim)
        self.b_dec2 = np.zeros((1, input_dim))

        # Momentum buffers
        self.v = {k: np.zeros_like(getattr(self, k)) for k in ["W_enc1", "b_enc1", "W_enc2", "b_enc2", "W_dec1", "b_dec1", "W_dec2", "b_dec2"]}

    def _relu(self, z): return np.maximum(0, z)
    def _sigmoid(self, z): return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def encode(self, X):
        h1 = self._relu(np.dot(X, self.W_enc1) + self.b_enc1)
        latent = np.dot(h1, self.W_enc2) + self.b_enc2
        return latent

    def decode(self, latent):
        h2 = self._relu(np.dot(latent, self.W_dec1) + self.b_dec1)
        recon = self._sigmoid(np.dot(h2, self.W_dec2) + self.b_dec2)
        return recon

    def forward(self, X):
        return self.decode(self.encode(X))

    def fit(self, X_clean, noise_factor=0.25, epochs=150, batch_size=32):
        n_samples = len(X_clean)
        for ep in range(epochs):
            # Inject noise for denoising capability
            X_noisy = X_clean + noise_factor * np.random.normal(0, 1.0, X_clean.shape)
            X_noisy = np.clip(X_noisy, 0.0, 1.0)

            # Shuffle
            perm = np.random.permutation(n_samples)
            X_n_shuff = X_noisy[perm]
            X_c_shuff = X_clean[perm]

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                batch_in = X_n_shuff[start:end]
                batch_target = X_c_shuff[start:end]
                m = len(batch_in)

                # Forward pass
                h1 = self._relu(np.dot(batch_in, self.W_enc1) + self.b_enc1)
                latent = np.dot(h1, self.W_enc2) + self.b_enc2
                h2 = self._relu(np.dot(latent, self.W_dec1) + self.b_dec1)
                z_out = np.dot(h2, self.W_dec2) + self.b_dec2
                recon = self._sigmoid(z_out)

                # Mean Squared Error loss gradient
                d_recon = (2.0 / m) * (recon - batch_target)
                d_z_out = d_recon * recon * (1.0 - recon)

                dW_dec2 = np.dot(h2.T, d_z_out)
                db_dec2 = np.sum(d_z_out, axis=0, keepdims=True)

                d_h2 = np.dot(d_z_out, self.W_dec2.T) * (h2 > 0)
                dW_dec1 = np.dot(latent.T, d_h2)
                db_dec1 = np.sum(d_h2, axis=0, keepdims=True)

                d_latent = np.dot(d_h2, self.W_dec1.T)
                dW_enc2 = np.dot(h1.T, d_latent)
                db_enc2 = np.sum(d_latent, axis=0, keepdims=True)

                d_h1 = np.dot(d_latent, self.W_enc2.T) * (h1 > 0)
                dW_enc1 = np.dot(batch_in.T, d_h1)
                db_enc1 = np.sum(d_h1, axis=0, keepdims=True)

                # Update with Polyak momentum (0.9)
                grads = {
                    "W_enc1": dW_enc1, "b_enc1": db_enc1,
                    "W_enc2": dW_enc2, "b_enc2": db_enc2,
                    "W_dec1": dW_dec1, "b_dec1": db_dec1,
                    "W_dec2": dW_dec2, "b_dec2": db_dec2
                }
                for k, g in grads.items():
                    self.v[k] = 0.9 * self.v[k] + self.lr * g
                    setattr(self, k, getattr(self, k) - self.v[k])

    def reconstruction_error(self, X):
        recon = self.forward(X)
        mse = np.mean((X - recon) ** 2, axis=1)
        return mse, recon

    def detect_anomalies(self, X, threshold=0.08):
        errors, recons = self.reconstruction_error(X)
        is_anomaly = errors > threshold
        return is_anomaly, errors, recons
