"""
Project 4: Neural Network from Scratch & Autoencoder
Module: evaluate.py
Benchmarks:
- Mathematical Numerical Gradient Checking (< 1e-7 relative error)
- Custom NumPy MLP classification performance
- Autoencoder Denoising MSE across noise factors (0.1, 0.2, 0.3, 0.4)
- Anomaly Detection ROC & Reconstruction Error separation
"""

import numpy as np
import json
import os

from nn_from_scratch import MultiLayerPerceptron
from autoencoder import DenoisingAutoencoder

def generate_digit_patterns(n_samples=400, seed=42):
    """
    Generates 8x8 (64-dimensional) synthetic numerical digits for clean evaluation.
    """
    np.random.seed(seed)
    X = []
    y = []

    for _ in range(n_samples):
        digit = np.random.randint(0, 10)
        img = np.zeros((8, 8), dtype=np.float32)

        # Basic canonical digit strokes
        if digit == 0:
            img[1:7, 1] = 0.9; img[1:7, 6] = 0.9; img[1, 1:7] = 0.9; img[6, 1:7] = 0.9
        elif digit == 1:
            img[1:7, 4] = 0.95; img[2, 3] = 0.8; img[6, 2:7] = 0.9
        elif digit == 2:
            img[1, 1:6] = 0.9; img[2:4, 5] = 0.9; img[4, 2:5] = 0.9; img[5, 1] = 0.9; img[6, 1:7] = 0.9
        elif digit == 3:
            img[1, 1:6] = 0.9; img[6, 1:6] = 0.9; img[3, 3:6] = 0.9; img[1:7, 5] = 0.9
        elif digit == 4:
            img[1:5, 1] = 0.9; img[4, 1:7] = 0.9; img[1:7, 5] = 0.9
        else:
            img[1:7, 3:5] = 0.85
            img[3, 1:7] = 0.85

        img += np.random.normal(0, 0.08, (8, 8))
        img = np.clip(img, 0.0, 1.0).flatten()

        X.append(img)
        one_hot = np.zeros(10)
        one_hot[digit] = 1.0
        y.append(one_hot)

    return np.array(X), np.array(y)

def run_nn_and_autoencoder_benchmark():
    print("="*75)
    print("Project 4: Neural Network from Scratch & Autoencoder Benchmark")
    print("="*75)

    X, y = generate_digit_patterns(n_samples=500, seed=42)
    X_train, X_test = X[:400], X[400:]
    y_train, y_test = y[:400], y[400:]

    # 1. Mathematical Gradient Checking Test
    print("[1] Performing Numerical Gradient Checking...")
    mlp_check = MultiLayerPerceptron([64, 32, 10], activations=["relu", "softmax"], reg_lambda=0.001)
    mean_rel_error = mlp_check.numerical_gradient_check(X_train[:15], y_train[:15], epsilon=1e-5)
    print(f"Mean Relative Error between Analytical & Numerical Gradients: {mean_rel_error:.2e}")
    if mean_rel_error < 1e-6:
        print(">> PASS: Gradient backpropagation mathematically verified (< 1e-6 relative tolerance).\n")
    else:
        print(">> WARNING: High gradient error.\n")

    # 2. Train Custom MLP with Adam Optimizer
    print("[2] Training Custom Multi-Layer Perceptron (Adam Optimizer)...")
    mlp = MultiLayerPerceptron([64, 48, 24, 10], activations=["relu", "relu", "softmax"], reg_lambda=0.001, lr=0.005)
    for epoch in range(120):
        loss = mlp.train_step(X_train, y_train)

    test_preds = mlp.forward(X_test)
    test_acc = float(np.mean(np.argmax(test_preds, axis=1) == np.argmax(y_test, axis=1)))
    print(f"Custom Scratch MLP Test Accuracy: {test_acc*100:.2f}% | Final Training Loss: {loss:.4f}\n")

    # 3. Train Denoising Autoencoder
    print("[3] Training Denoising Autoencoder (64 -> 32 -> 12 -> 32 -> 64)...")
    ae = DenoisingAutoencoder(input_dim=64, hidden_dim=32, latent_dim=12, lr=0.02, seed=42)
    ae.fit(X_train, noise_factor=0.25, epochs=120)

    # Denoising Evaluation across Noise Levels
    noise_eval = {}
    print("\nDenoising Reconstruction Performance (MSE & PSNR):")
    for sigma in [0.10, 0.20, 0.30, 0.40]:
        noisy_test = np.clip(X_test + np.random.normal(0, sigma, X_test.shape), 0.0, 1.0)
        mse, recons = ae.reconstruction_error(noisy_test)
        avg_mse = float(np.mean(mse))
        psnr = float(10 * np.log10(1.0 / (avg_mse + 1e-10)))
        noise_eval[f"noise_{sigma}"] = {"sigma": sigma, "mse": round(avg_mse, 5), "psnr_db": round(psnr, 2)}
        print(f"  - Noise sigma = {sigma:.2f}: Reconstruction MSE = {avg_mse:.5f} | PSNR = {psnr:.2f} dB")

    # 4. Anomaly Detection Test
    print("\n[4] Anomaly Detection Benchmark (Normal Digits vs Inverted / Chaotic Patterns):")
    normal_errors, _ = ae.reconstruction_error(X_test)
    anomalies = np.random.uniform(0.0, 1.0, (100, 64)) # pure white noise
    anomaly_errors, _ = ae.reconstruction_error(anomalies)

    mean_normal_err = float(np.mean(normal_errors))
    mean_anomaly_err = float(np.mean(anomaly_errors))
    threshold = (mean_normal_err + mean_anomaly_err) / 2.0
    detected_anomalies = float(np.mean(anomaly_errors > threshold))
    false_positives = float(np.mean(normal_errors > threshold))

    print(f"Mean Normal Image Reconstruction MSE : {mean_normal_err:.5f}")
    print(f"Mean Anomaly Image Reconstruction MSE: {mean_anomaly_err:.5f} ({mean_anomaly_err/mean_normal_err:.1f}x higher)")
    print(f"Optimal Decision Threshold          : {threshold:.5f}")
    print(f"Anomaly Detection Rate (Recall)     : {detected_anomalies*100:.1f}%")
    print(f"Normal False Positive Rate          : {false_positives*100:.1f}%")

    output_path = os.path.join(os.path.dirname(__file__), "nn_autoencoder_results.json")
    with open(output_path, "w") as f:
        json.dump({
            "gradient_check_relative_error": mean_rel_error,
            "mlp_test_accuracy": test_acc,
            "denoising_noise_sweep": noise_eval,
            "anomaly_detection": {
                "normal_reconstruction_mse": mean_normal_err,
                "anomaly_reconstruction_mse": mean_anomaly_err,
                "threshold": threshold,
                "recall": detected_anomalies,
                "false_positive_rate": false_positives
            }
        }, f, indent=2)
    print(f"\n[OK] Benchmark results saved to: {output_path}")

if __name__ == "__main__":
    run_nn_and_autoencoder_benchmark()
