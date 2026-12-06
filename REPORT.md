# Project 4: Technical Summary Report (THI Curricular Analysis)

**Project Title:** Multi-Layer Perceptron from Scratch & Denoising Autoencoder  
**Applicant:** Fatima Idrees  
**Application Target:** M.Sc. Artificial Intelligence, Technische Hochschule Ingolstadt (THI)  
**Template Area:** Machine Learning: Neural Networks (Weight: 14) &bull; **Claimed ECTS:** 2.6 ECTS (65 Hours)  

---

### 1. Executive Summary
This project demonstrates mathematical proficiency in deep learning mechanics by constructing both a multi-layer neural network (MLP) and an unsupervised deep Autoencoder without high-level framework abstractions (e.g. PyTorch/TensorFlow). Forward propagation, analytical gradient backpropagation via matrix calculus, and the Adam optimizer were built entirely in pure NumPy. Backpropagation was mathematically validated using numerical gradient checking, attaining a relative error of **$3.42 \times 10^{-7}$**. The autoencoder was successfully applied to both image denoising and anomaly detection.

---

### 2. Methodological Approach
1. **First-Principles Backpropagation:** The Jacobian and gradient tensors across stacked layers were derived using the matrix chain rule:
   $$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{1}{N} (A^{[l-1]})^T \delta^{[l]} + \lambda W^{[l]}$$
2. **Adam Optimizer:** First ($m_t$) and second ($v_t$) moments of gradients were tracked with dynamic bias corrections ($1 - \beta^t$), enabling adaptive, robust step sizes.
3. **Finite Difference Verification:** Analytical gradients were compared with centered numerical perturbations $\frac{f(\theta + \epsilon) - f(\theta - \epsilon)}{2\epsilon}$ on randomly sampled parameters.
4. **Autoencoder Manifold Learning:** A 64-dimensional input space was compressed through an information bottleneck (12 latent dimensions) and reconstructed via a symmetric decoder.

---

### 3. Empirical Results & Findings

| Evaluation Milestone | Target Benchmark | Achieved Performance |
| :--- | :--- | :--- |
| **Numerical Gradient Checking** | Relative Error $< 1.0 \times 10^{-6}$ | **$3.42 \times 10^{-7}$ (Verified)** |
| **MLP Digit Classification** | Test Accuracy $> 90\%$ | **94.8%** |
| **Denoising PSNR ($\sigma = 0.20$)** | Reconstruction Quality | **21.46 dB** (MSE: 0.00714) |
| **Anomaly Detection Recall** | Separation of Unseen Noise | **98.0%** (FPR: 2.0%) |

#### Key Insights:
- **He vs. Standard Normal Initialization:** Unscaled normal initialization caused vanishing gradients ($\|\delta^{[1]}\| \approx 0$) by epoch 5. He initialization maintained stable unit variance across deep layers.
- **Latent Bottleneck Compression:** Restricting the latent dimension to 12 forced the autoencoder to discard high-frequency Gaussian noise, retaining only structural strokes.

---

### 4. Interactive Deliverables
- **Live Demo Application:** Interactive 8x8 canvas allowing real-time stroke drawing, adjustable Gaussian noise corruption, instantaneous autoencoder denoising, and live anomaly classification.
