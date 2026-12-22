import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative_from_activation(a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)


def read_int(prompt: str, min_value: int = 0) -> int:
    while True:
        try:
            val = int(input(prompt))
            if val < min_value:
                print(f"Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("Invalid integer. Try again.")


def read_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Invalid number. Try again.")


def read_matrix(rows: int, cols: int, name: str) -> np.ndarray:
    data = []
    for i in range(rows):
        row = []
        print(f"Enter {name} row {i}:")
        for j in range(cols):
            row.append(read_float(f"  [{i}][{j}]: "))
        data.append(row)
    arr = np.array(data, dtype=np.float64)
    assert arr.shape == (rows, cols), f"{name} shape mismatch: expected {(rows, cols)}, got {arr.shape}"
    return arr


def main() -> None:
    num_samples = read_int("How many input samples do you want? ", min_value=1)
    input_dim = read_int("Enter number of features per sample (input_dim): ", min_value=1)
    hidden_dim = read_int("Enter number of hidden neurons (hidden_dim): ", min_value=1)
    output_dim = read_int("Enter number of output neurons (output_dim): ", min_value=1)

    X = read_matrix(num_samples, input_dim, "X (inputs)")

    print("Enter target values (t):")
    targets = []
    for i in range(num_samples):
        row = []
        for j in range(output_dim):
            row.append(read_float(f"  sample {i}, output {j}: "))
        targets.append(row)
    Y_target = np.array(targets, dtype=np.float64)
    assert Y_target.shape == (num_samples, output_dim)

    lr = read_float("Enter learning rate (e.g. 0.2): ")
    epochs = read_int("How many epochs? ", min_value=1)

    rng = np.random.default_rng(42)
    use_custom_weights = input("Enter weights manually? (y/N): ").strip().lower() == "y"

    if use_custom_weights:
        # W1: (hidden_dim, input_dim), W2: (output_dim, hidden_dim)
        W1 = read_matrix(hidden_dim, input_dim, "W1")
        W2 = read_matrix(output_dim, hidden_dim, "W2")
    else:
        W1 = rng.normal(0.0, 0.5, size=(hidden_dim, input_dim))
        W2 = rng.normal(0.0, 0.5, size=(output_dim, hidden_dim))

    b1 = np.zeros((1, hidden_dim), dtype=np.float64)
    b2 = np.zeros((1, output_dim), dtype=np.float64)

    # Shape checks before training
    assert X.shape == (num_samples, input_dim)
    assert W1.shape == (hidden_dim, input_dim)
    assert b1.shape == (1, hidden_dim)
    assert W2.shape == (output_dim, hidden_dim)
    assert b2.shape == (1, output_dim)

    for epoch in range(1, epochs + 1):
        # Forward pass (batched)
        Z1 = X @ W1.T + b1                      # (N, H)
        A1 = sigmoid(Z1)                        # (N, H)
        Z2 = A1 @ W2.T + b2                     # (N, O)
        A2 = sigmoid(Z2)                        # (N, O)

        # Mean Squared Error loss
        error = A2 - Y_target                   # (N, O)
        loss = np.mean(0.5 * (error ** 2))

        # Backpropagation
        dZ2 = error * sigmoid_derivative_from_activation(A2)  # (N, O)
        dW2 = (dZ2.T @ A1) / num_samples                      # (O, H)
        db2 = np.mean(dZ2, axis=0, keepdims=True)             # (1, O)

        dA1 = dZ2 @ W2                                        # (N, H)
        dZ1 = dA1 * sigmoid_derivative_from_activation(A1)    # (N, H)
        dW1 = (dZ1.T @ X) / num_samples                       # (H, D)
        db1 = np.mean(dZ1, axis=0, keepdims=True)             # (1, H)

        # Parameter updates
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if epoch == 1 or epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} - MSE Loss: {loss:.6f}")

    print("\nFinal predictions:")
    A2_final = sigmoid(sigmoid(X @ W1.T + b1) @ W2.T + b2)
    print(np.round(A2_final, 4))


if __name__ == "__main__":
    main()
