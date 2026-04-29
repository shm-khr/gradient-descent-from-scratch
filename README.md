# Gradient Descent from Scratch — Linear Regression

An optimized gradient descent implementation built iteratively from scratch in Python with no ML libraries — starting from single-variable regression and working up to polynomial regression with ridge regularization and Hessian preconditioning. Trained on the California Housing dataset.

---

## Notebooks

Built progressively across three notebooks:

| Notebook | Description |
|---|---|
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shm-khr/gradient-descent-from-scratch/blob/main/1_Var_GD.ipynb) | Single-variable gradient descent |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shm-khr/gradient-descent-from-scratch/blob/main/Multivariable_linear.ipynb) | Multi-variable linear regression |
| [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shm-khr/gradient-descent-from-scratch/blob/main/Multivar_Poly.ipynb) | Polynomial regression with ridge regularization + Hessian preconditioning |

---

## What I built

- Single-variable gradient descent implemented from scratch to understand the core update rule
- Extended to multi-variable linear regression with manual vectorization using NumPy
- Polynomial feature expansion (degree 2) to capture non-linear relationships in the data
- Ridge regularization (L2) to prevent overfitting
- Diagonal Hessian preconditioning to scale gradient steps — approximates a second-order optimizer for faster, more stable convergence
- All math implemented manually — no ML libraries used for the model itself

## Dataset

California Housing — predicting median house prices from 8 features across ~20,000 samples.

## Results

| | R² Score |
|---|---|
| Training data | 0.64 |
| Test data (unseen) | 0.61 |

Training and test scores are close, indicating the model generalises well without overfitting — a direct effect of the ridge regularisation term. Results are reproducible with `np.random.seed(42)`. Without a fixed seed, test R² varies between ~0.35 and 0.61 depending on weight initialization.

## Tech

Python, NumPy, Pandas, scikit-learn (dataset loading and polynomial features only)
