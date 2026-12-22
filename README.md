# Neural Networks From Scratch (NumPy)

A clean, educational repository implementing foundational neural network algorithms from scratch using `NumPy`.

## Repository Contents

* **`addaline_2.py`**: Implements the **ADALINE (Adaptive Linear Neuron)** model trained with the Widrow-Hoff (LMS) delta rule on a 3-sample, 3-feature dataset (`X`) over 10 epochs.
  * Computes the linear net input (`np.dot(x, w)`) and updates weights using the pre-activation error (`target - net_y`) with learning rate `eta = 0.2`.
  * Uses a bipolar step function (`pulse`: `-1` / `1`) for discrete prediction logging.
* **`Bp_hidden_layer.py`**: An interactive CLI implementation of a **2-layer Neural Network (Hidden Layer + Output Layer)** trained with batched **Backpropagation**.
  * Prompts the user for sample count, input/hidden/output dimensions, input matrix `X`, target matrix `Y_target`, learning rate, and epochs (with optional manual or random weight initialization).
  * Uses numerically stable `sigmoid` activations, `MSE` loss tracking, explicit shape assertions, and bias updates (`b1`, `b2`).

## Requirements

* Python 3.x
* `numpy`

Install `numpy`:

```bash
pip install numpy
```

## Usage

Run either script directly from the repository root:

```bash
python addaline_2.py
python Bp_hidden_layer.py
```

## Example Flow (`Bp_hidden_layer.py`)

When running `Bp_hidden_layer.py`, you will be guided through entering:
1. Dataset and network dimensions (`num_samples`, `input_dim`, `hidden_dim`, `output_dim`).
2. Input matrix `X` and target matrix `Y_target`.
3. Training hyperparameters (`lr`, `epochs`).
4. Weight initialization choice (manual entry or seeded random normal initialization).

The script logs the Mean Squared Error (MSE) loss across training milestones and prints the final rounded predictions.