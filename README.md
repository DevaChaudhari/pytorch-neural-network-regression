# Neural Network Regression with PyTorch

Hands-on practice building and training neural networks in PyTorch, from a single linear layer up to a 6-layer deep network fitting non-linear data. Each experiment uses a real or synthetic dataset, a target validation loss, and tuning of architecture and hyperparameters to reach it.

## Architecture

![Neural Network Regression with PyTorch architecture](docs/architecture.png)

From a single linear layer to a six-layer network, all trained through one reusable training class.

## Skills practised

- **PyTorch fundamentals**: tensors, `nn.Linear`, `nn.Sequential`, activation functions (Tanh), `MSELoss`, SGD optimizer
- **Data pipelines**: `TensorDataset`, `random_split` for train/validation splits, mini-batch `DataLoader`s
- **Reusable training loop**: a `ModelBuilder` class that handles training and validation steps, loss tracking, device selection (CPU/GPU), reproducible seeding and prediction
- **Model design and tuning**: choosing depth, width, learning rate, batch size and number of epochs
- **Feature normalization**: standardising inputs and measuring its effect on training stability and loss
- **Diagnosing training**: reading loss curves to spot instability, underfitting and overfitting
- **Linear algebra behind layers**: reproducing an `nn.Linear` output by hand (`y = x Wᵀ + b`)

## Results

| Experiment | Dataset | Model | Target val. MSE | Final val. MSE |
|---|---|---|---|---|
| Linear regression | Experience vs. salary (1,000 rows) | `Linear(1, 1)` | < 30 | **25.53** |
| Multiple regression | Red wine quality (1,599 rows, 11 features) | 11 → 8 → 4 → 1, Tanh | < 0.43 | **0.392** (normalized) |
| Non-linear regression | Single-variable curve | 1 → 512 → 256 → 128 → 64 → 32 → 1, Tanh | < 0.005 | **0.0030** |

**Effect of feature normalization (wine dataset):** with the same architecture and hyperparameters, standardising the features cut the training loss by about 21% (0.446 → 0.351) and the validation loss by about 2% (0.400 → 0.392). It also made the loss curves much smoother. The raw wine features have very different scales (density ≈ 1, total sulfur dioxide up to 289), which gives some weights far larger gradients than others and pushes Tanh units into saturation.

## Repository contents

| File | Description |
|---|---|
| [neural_network_regression.ipynb](neural_network_regression.ipynb) | The three regression experiments, with outputs and loss plots |
| [linear_layer_explained.ipynb](linear_layer_explained.ipynb) | What `nn.Linear` computes, reproduced step by step with NumPy |
| [model_builder.py](model_builder.py) | `ModelBuilder` training class (train/validation loop, loss tracking, plotting) |
| [plot_utils.py](plot_utils.py) | Plotting helpers for predictions and model fits |
| [datasets/](datasets/) | All datasets used (CSV) |

### Datasets

- `datasets/Experience-Salary/Experience-Salary.csv`: work experience (months) vs. monthly salary (thousand dollars)
- `datasets/Wine/wine_quality/winequality-red.csv`: Red Wine Quality, UCI Machine Learning Repository (Cortez et al., 2009)
- `datasets/non-linear-single-var.csv`: synthetic single-variable non-linear data
- `datasets/quadratic_data.csv`, `datasets/Student_Performance.csv`: extra regression datasets for further practice

## Running locally

```bash
pip install -r requirements.txt
jupyter notebook neural_network_regression.ipynb
```

Runs on CPU. A CUDA GPU is used automatically if available. The deep network in experiment 3 trains for 4,000 epochs, which takes a few minutes on CPU.
