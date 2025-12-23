# 🧠 Neural Heart: Evolution of Neural Art from Scratch

<p align="center">
  <img src="assets/nn.gif" width="500">
</p>

A pure **NumPy-based** deep learning project that demonstrates the step-by-step evolution of a neural network learning to draw a parametric heart curve.  
This project intentionally avoids high-level frameworks such as PyTorch or TensorFlow to showcase the raw beauty of **matrix calculus**, **gradient-based optimization**, and **learning dynamics**.

---

## ❓ Why This Project?

Most neural network demonstrations focus on classification tasks such as MNIST.
This project explores a different paradigm: **learning a continuous parametric curve** purely through regression and gradient descent.

The goal is not performance — the goal is understanding.

---

## 🧠 Network Architecture

- **Input**: 1D parameter \( t \in [0, 1] \)
- **Hidden Layers**: Fully connected (16 → 16)
- **Output**: 2D coordinates (x, y)
- **Activation**:
  - Sigmoid (hidden layers)
  - Linear (output layer)
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (implemented from scratch)
- **Initialization**: He Initialization

---

## 🚀 Technical Highlights

- **From-Scratch Architecture**  
  A flexible Multi-Layer Perceptron (MLP implemented using only NumPy.

- **Adam Optimizer**  
  Manual implementation of Adaptive Moment Estimation with bias correction.

- **Dynamic Training Visualization**  
  An exponential training schedule that starts with 1 iteration per frame to
  capture early stochastic behavior and accelerates as the model converges.

- **He Initialization**  
  Stabilizes variance propagation and prevents vanishing/exploding gradients.

---

## 📁 Modular File Structure

- `network.py`  
  Core neural network engine (`HeartNN`) with dynamic backpropagation.

- `activations.py`  
  Mathematical definitions of activation functions and derivatives.

- `training.py`  
  Parametric dataset generation based on the heart equation.

- `visualizer.py`  
  Visualization dashboard for generating high-quality training animations.

- `main.py`  
  Entry point for rendering the neural heart evolution.

---

## 📈 Learning Evolution (Cinematic Mode)

The primary visualization consists of three synchronized panels:

1. **Neural Art Panel**  
   Ghostly lines representing the network’s evolving belief of the target shape.

2. **Loss Panel**  
   Real-time Mean Squared Error tracking with adaptive scaling.

3. **Weight Panel**  
   A heatmap of hidden-layer weights, revealing internal representation changes.

---

## 🔁 Iteration-Based Evolution

<p align="center">
  <img src="assets/neural_heart.gif" width="400">
</p>

In addition to cinematic training, the project also visualizes the network output
at fixed training iteration checkpoints.  
This mode reveals how a random function gradually morphs into a recognizable
heart shape as learning progresses.

---

## 📓 Interactive Notebook

For a transparent, step-by-step exploration of the learning process — including
individual plots, loss curves, and weight visualizations — see the Jupyter notebook:

- `notebooks/neural_heart_exploration.ipynb`

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python main.py

