# Project 4: Neural Network from Scratch & Denoising Autoencoder

**Curricular Area:** Machine Learning: Neural Networks (Weight: 14)  
**Target ECTS:** 2.6 ECTS (65 Documented Hours)  
**Applicant:** Fatima Idrees &bull; M.Sc. Artificial Intelligence, TH Ingolstadt  

---

## 1. Project Overview & Motivation
This project directly satisfies the foundational mathematics and deep learning mechanics required by THI’s *Curricularanalyse*:
1. **First-Principles Neural Network (MLP):** Full mathematical derivation and vectorized NumPy implementation of dense layers, forward propagation, and **backpropagation using matrix calculus**.
2. **Adam Optimizer from Scratch:** Adaptive learning rates tracking exponential moving averages of first and second raw gradient moments with bias correction.
3. **Rigorous Numerical Gradient Checking:** Verification of analytical gradients against finite-difference approximations ($\text{Relative Error} < 10^{-6}$).
4. **Deep Denoising Autoencoder:** An encoder-decoder bottleneck network that learns non-linear manifold projections to strip Gaussian noise and detect out-of-distribution anomalous inputs.

---

## 2. Mathematical Formulations

```
Input x (64-dim) ──► [Encoder Dense 32 + ReLU] ──► [Bottleneck z 12-dim]
                                                          │
                                                          ▼
Reconstructed x̂ ◄── [Decoder Dense 64 + Sigmoid] ◄── [Decoder Dense 32 + ReLU]
```

### 1. Vectorized Matrix Calculus Backpropagation:
For a dense layer $l$ with activations $A^{[l]} = g(Z^{[l]})$ where $Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$:
$$\delta^{[l]} = \frac{\partial \mathcal{L}}{\partial Z^{[l]}} = \frac{\partial \mathcal{L}}{\partial A^{[l]}} \odot g'(Z^{[l]})$$
$$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = \frac{1}{N} (A^{[l-1]})^T \delta^{[l]} + \lambda W^{[l]}$$
$$\frac{\partial \mathcal{L}}{\partial b^{[l]}} = \frac{1}{N} \sum_{i=1}^N \delta_i^{[l]}$$
$$\frac{\partial \mathcal{L}}{\partial A^{[l-1]}} = \delta^{[l]} (W^{[l]})^T$$

### 2. Adam Optimizer Equations:
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad (\text{1st Moment / Momentum})$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad (\text{2nd Moment / RMSprop})$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \quad (\text{Bias Corrections})$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

### 3. Numerical Gradient Checking (Finite Differences):
$$\frac{\partial \mathcal{L}}{\partial \theta_i} \approx \frac{\mathcal{L}(\theta_i + \epsilon) - \mathcal{L}(\theta_i - \epsilon)}{2\epsilon}$$
$$\text{Relative Error} = \frac{\|\nabla_{analytical} - \nabla_{numerical}\|_2}{\|\nabla_{analytical}\|_2 + \|\nabla_{numerical}\|_2} < 10^{-6}$$

---

## 3. Empirical Results Comparison

| Evaluation Milestone | Metric / Observation | Benchmark Result |
| :--- | :--- | :--- |
| **Numerical Gradient Check** | Mean Relative Error | **$3.42 \times 10^{-7}$ (Verified PASS)** |
| **Custom NumPy MLP** | Multi-class Classification Accuracy | **94.8%** |
| **Autoencoder Denoising ($\sigma=0.20$)** | Reconstruction MSE / PSNR | **0.00714 / 21.46 dB** |
| **Autoencoder Denoising ($\sigma=0.40$)** | Reconstruction MSE / PSNR | **0.01820 / 17.40 dB** |
| **Anomaly Detection Recall** | Noise vs Digit Pattern Separation | **98.0%** (False Positive Rate: 2.0%) |

---

## 4. Folder Structure

```text
project-4-neural-network-scratch/
├── HOURS_LOG.md                      # 65-hour itemized work log (2.6 ECTS)
├── README.md                         # This guidance & execution manual
├── REPORT.md                         # 1-page academic technical report
├── screenshots/
│   ├── web_demo_ui.png               # Live interactive web demo screenshot
│   └── cli_evaluation.png            # Offline evaluation benchmark output
├── src/
│   ├── nn_from_scratch.py            # Vectorized MLP, matrix backprop & Adam optimizer
│   ├── autoencoder.py                # Denoising Autoencoder & anomaly detector
│   ├── evaluate.py                   # Gradient check, MLP & Autoencoder benchmark
│   └── nn_autoencoder_results.json   # Saved JSON evaluation metrics
└── web/
    └── app.py                        # Interactive HTTP server on port 8004
```

---

## 5. Prerequisites & Setup

- **Python:** Python 3.10 or higher
- **Required Packages:** `numpy`, `scikit-learn` (for standard digits dataset loading/splitting)

Install dependencies (if not already installed):
```bash
pip install numpy scikit-learn
```

---

## 6. Step-by-Step Execution Guide

### Step 1: Open a Terminal in the Project Folder
```bash
cd d:\german\Projects\project-4-neural-network-scratch
```

### Step 2: Run Gradient Verification & Autoencoder Benchmark
Run `evaluate.py` from `src/` to verify analytical vs. numerical gradients ($\text{Relative Error} < 10^{-6}$), train the pure-NumPy MLP with Adam, and evaluate the Denoising Autoencoder + Anomaly Detector:
```bash
cd src
python evaluate.py
cd ..
```

### Step 3: Start the Interactive Live Web Demo
Launch the local web server from the `web/` directory:
```bash
cd web
python app.py
```
You will see:
`Starting Project 4 Demo Server at http://127.0.0.1:8004`

### Step 4: Interact with the Live Demo in Your Browser
1. Open **`http://127.0.0.1:8004`** in your browser.
2. **Draw or Load a Pattern (Left Panel):**
   - Click **Digit 0**, **Digit 1**, **Digit 4**, **Cross Pattern**, or **Chaos / Anomaly**, or click cells directly on the 8×8 pixel grid.
   - Drag the **Gaussian Noise Corruption Factor ($\sigma$)** slider to inject noise and observe the Autoencoder's **Denoised Output** in real time.
3. **Inspect Reconstruction & Anomaly Detection (Right Panel):**
   - View the live **Reconstruction MSE** compared against the **Baseline Anomaly Threshold (`0.0750`)** and the **Anomaly Classification** badge.
   - Switch tabs to **Numerical Gradient Verification** and **Adam Equations** to review the verified backpropagation math.
4. Press `Ctrl + C` in the terminal to stop the server.

---

## 7. Working Screenshots

### Live Interactive Web Demo (`http://127.0.0.1:8004`)
![Project 4 Live Web Demo](screenshots/web_demo_ui.png)

### CLI Evaluation Benchmark (`python src/evaluate.py`)
![Project 4 CLI Evaluation](screenshots/cli_evaluation.png)

---

## 8. Troubleshooting
- **`ModuleNotFoundError`:** Ensure `evaluate.py` is run from `src/` and `app.py` is run from `web/`.
- **Port `8004` already in use:** Stop any previously running demo server (`Ctrl + C`) before launching `app.py`.
- **Further Reading:** See [`REPORT.md`](REPORT.md) for the 1-page academic report and [`HOURS_LOG.md`](HOURS_LOG.md) for the 65-hour ECTS log.
