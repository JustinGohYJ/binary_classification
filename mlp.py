
import random
import math

import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import os

CPU_THREADS = os.cpu_count() or 1
IMAGE_THREADS = CPU_THREADS

# Initialisation

def xavier_init(fan_in: int, fan_out: int) -> float:
    return math.sqrt(6 / (fan_in + fan_out))


def he_init(fan_in: int) -> float:
    return math.sqrt(6 / fan_in)


def sigmoid(val: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * val))


def relu(val: np.ndarray) -> np.ndarray:
    return np.maximum(0, val)


# Image loading

def img_input(path) -> np.ndarray:
    with Image.open(path) as img:
        rgb_img = img.convert("L")
        pixels = np.asarray(rgb_img, dtype=np.float32)

    return pixels.flatten() / 255.0


def load_batch(batch: list) -> tuple[np.ndarray, np.ndarray]:

    paths = [path for path, label in batch]
    labels = [label for path, label in batch]

    with ThreadPoolExecutor(max_workers=IMAGE_THREADS) as executor:
        images = list(executor.map(img_input, paths))

    X = np.stack(images)
    Y = np.array(labels, dtype=np.float32).reshape(-1, 1)

    return X, Y


# Network initialisation

def init_network(*layers: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    w = []
    b = []

    for layer in range(len(layers) - 1):

        if layer == len(layers) - 2:
            w_val = xavier_init(layers[layer], layers[layer + 1])
        else:
            w_val = he_init(layers[layer])

        w_layer = np.random.uniform(
            low=-w_val,
            high=w_val,
            size=(layers[layer], layers[layer + 1])
        ).astype(np.float32)

        b_layer = np.zeros(
            (1, layers[layer + 1]),
            dtype=np.float32
        )

        w.append(w_layer)
        b.append(b_layer)

    return w, b


# Forward propagation
# X shape: (batch_size, input_features)

def forward_propagation(
    X: np.ndarray,
    w: list[np.ndarray],
    b: list[np.ndarray],
    dropout: float = 0.0
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None]]:

    if not 0 <= dropout < 1:
        raise ValueError("Dropout must be between 0 and 1.")

    Z = []
    A = []
    masks = []

    keep_prob = 1.0 - dropout

    for i in range(len(w)):

        if i == 0:
            prev_a = X
        else:
            prev_a = A[-1]

        z = np.dot(prev_a, w[i]) + b[i]

        if i == len(w) - 1:
            a = sigmoid(z)
            dropout_mask = None

        else:
            a = relu(z)

            if dropout > 0:
                dropout_mask = np.random.random(a.shape) < keep_prob
                a = a * dropout_mask / keep_prob
            else:
                dropout_mask = None

        Z.append(z)
        A.append(a)
        masks.append(dropout_mask)

    return Z, A, masks


# Backward propagation
# Calculates gradients for the entire mini-batch

def back_propagation(
    X: np.ndarray,
    w: list[np.ndarray],
    Z: list[np.ndarray],
    A: list[np.ndarray],
    Y: np.ndarray,
    masks: list[np.ndarray | None],
    dropout: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:

    keep_prob = 1.0 - dropout
    batch_size = X.shape[0]

    dZ = [None] * len(w)
    dW = [None] * len(w)
    dB = [None] * len(w)

    # Output layer
    # Sigmoid + binary cross-entropy

    dZ[-1] = A[-1] - Y

    # Hidden layers

    for i in range(len(w) - 2, -1, -1):

        dA = np.dot(dZ[i + 1], w[i + 1].T)

        if masks[i] is not None:
            dA = dA * masks[i] / keep_prob

        dZ[i] = dA * (Z[i] > 0)

    # Calculate weight and bias gradients

    for i in range(len(w)):

        if i == 0:
            prev_A = X
        else:
            prev_A = A[i - 1]

        dW[i] = np.dot(prev_A.T, dZ[i]) / batch_size

        dB[i] = np.sum(
            dZ[i],
            axis=0,
            keepdims=True
        ) / batch_size

    return dW, dB


# Loss

def obtain_loss(Y: np.ndarray, predictions: np.ndarray) -> float:

    predictions = np.clip(
        predictions,
        1e-15,
        1 - 1e-15
    )

    loss = -(
        Y * np.log(predictions)
        + (1 - Y) * np.log(1 - predictions)
    )

    return float(np.mean(loss))


# Momentum optimiser
class Momentum:
    def __init__(self, w, b, beta=0.9):
        self.beta = beta
        self.m_w = [np.zeros_like(wi) for wi in w]
        self.m_b = [np.zeros_like(bi) for bi in b]

    # heavy ball alg
    def update(self, dw, db, w, b, learning_rate):
        for i in range(len(w)):
            self.m_w[i] = self.beta * self.m_w[i] + dw[i]
            w[i] -= learning_rate * self.m_w[i]

            self.m_b[i] = self.beta * self.m_b[i] + db[i]
            b[i] -= learning_rate * self.m_b[i]

        return w, b


# Mini-batch training

def run_mini_batch(
    batch: list,
    w: list[np.ndarray],
    b: list[np.ndarray],
    learning_rate: float,
    optimizer: Momentum,
    dropout: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:

    # Load entire batch

    X, Y = load_batch(batch)

    # Forward propagation

    Z, A, masks = forward_propagation(
        X, w, b, dropout
    )

    # Backward propagation

    dW, dB = back_propagation(
        X, w, Z, A, Y, masks, dropout
    )

    # Update parameters

    w, b = optimizer.update(
        dW, dB, w, b, learning_rate
    )

    return w, b


# Full training pass

def full_pass(
    train: list,
    w: list[np.ndarray],
    b: list[np.ndarray],
    learning_rate: float,
    batch_size: int,
    optimizer: Momentum,
    dropout: float = 0.0
) -> tuple[list[np.ndarray], list[np.ndarray]]:

    random.shuffle(train)

    train_amt = len(train)
    total_batches = math.ceil(train_amt / batch_size)

    for batch_number, start in enumerate(
        range(0, train_amt, batch_size)
    ):

        batch = train[start:start + batch_size]

        w, b = run_mini_batch(
            batch,
            w,
            b,
            learning_rate,
            optimizer,
            dropout
        )

        print(
            f"\rMini-batch {batch_number + 1}/{total_batches}",
            end="",
            flush=True
        )

    print()

    return w, b


# Evaluation

def evaluate(
    samples: list,
    w: list[np.ndarray],
    b: list[np.ndarray],
    batch_size: int = 64
) -> tuple[float, float]:

    total_loss = 0.0
    total_correct = 0
    total_samples = len(samples)

    for start in range(0, total_samples, batch_size):

        batch = samples[start:start + batch_size]

        X, Y = load_batch(batch)

        Z, A, masks = forward_propagation(X, w, b)

        predictions = A[-1]

        total_loss += obtain_loss(Y, predictions) * len(batch)

        guesses = predictions >= 0.5

        total_correct += np.sum(
            guesses == Y
        )

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, float(accuracy)


# Confusion matrix predictions

def obtain_predictions(
    samples: list,
    w: list[np.ndarray],
    b: list[np.ndarray],
    batch_size: int = 64
) -> tuple[list[int], list[int]]:

    true_labels = []
    predicted_labels = []

    for start in range(0, len(samples), batch_size):

        batch = samples[start:start + batch_size]

        X, Y = load_batch(batch)

        Z, A, masks = forward_propagation(X, w, b)

        predictions = (A[-1] >= 0.5).astype(int)

        true_labels.extend(Y.flatten().astype(int).tolist())
        predicted_labels.extend(predictions.flatten().tolist())

    return true_labels, predicted_labels
