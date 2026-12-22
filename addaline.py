import numpy as np


def pulse(sum_y: float) -> int:
    return -1 if sum_y < 0 else 1


# 3 samples, each with 3 features
x1 = np.array([1.0, 1.0, 0.0], dtype=np.float64)
x2 = np.array([1.0, 0.0, 1.0], dtype=np.float64)
x3 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
X = np.vstack([x1, x2, x3])

t = np.array([1.0, 1.0, -1.0], dtype=np.float64)
w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
eta = 0.2


def ans_y(x: np.ndarray, w: np.ndarray) -> tuple[float, int]:
    net_y = float(np.dot(x, w))
    y_p = pulse(net_y)
    return net_y, y_p


def modify_w(target: float, net_y: float, x: np.ndarray, w: np.ndarray, lr: float) -> np.ndarray:
    # Widrow-Hoff (LMS) rule uses the linear output before thresholding
    error = target - net_y
    delta_w = lr * error * x
    return w + delta_w


epochs = 10
num_samples = X.shape[0]

for epoch in range(epochs):
    for i in range(num_samples):
        sample = X[i]
        net_y, y_p = ans_y(sample, w)
        w = modify_w(t[i], net_y, sample, w, eta)
        print(f"epoch {epoch + 1}, sample {i + 1}: y_pred={y_p}, w={np.round(w, 4)}")