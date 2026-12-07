import random
from pathlib import Path

import numpy as np
import math
from . import colour
from . import augmentation
import os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import time

EULER = 2.718281828459045
CPU_THREADS = os.cpu_count() or 1

# for sigmoid
def xavier_init(fan_in, fan_out) -> float:
    val = 6 / (fan_in + fan_out)
    val = math.sqrt(val)
    return val


# for relu
def he_init(fan_in) -> float:
    return math.sqrt(6 / fan_in)


# mathematical equivalent
def sigmoid(val) -> np.array:
    return (0.5 * (1 + np.tanh(0.5 * val)))


def delta_sigmoid(val_a) -> np.array:
    #element wise multiplication
    return val_a * (1 - val_a)


def leaky_relu(val) -> np.array:
    return np.maximum(0.01 * val, val)


def delta_leaky_relu(val_z) -> np.array:
    return np.where(val_z > 0, 1.0, 0.01)


# Return 1d matrix of pixels of size (size x size x 3)
def img_input(path) -> np.arary:
    img = Image.open(path)
    rgb_img = img.convert("RGB")
    
    # convert to r,g,b,r,g,b,r,g,b,... [0-1]
    pixels = np.array(rgb_img).flatten()
    pixels = pixels / 255

    return pixels

def load_batch(batch):
    '''
    this has the sole purpose of loading batch into memory
    this will turn it to numpy array immediately
    increasing dimensionality by 1
    with each image and label stacking on top of each other
    '''
    img_paths = [path for path, label in batch]
    labels = [label for path, label in batch]

    with ThreadPoolExecutor(max_workers=CPU_THREADS) as executor:
        images = list(executor.map(img_input, img_paths))

    X = np.stack(images)
    # column vector
    Y = np.array(labels).reshape(-1, 1)
    
    return X, Y


# he init for all except last
def init_network(*layers):
    '''
    W is a list of 2d matrix for each layer
    b is a list of 1d matrix for each layer
    '''
    w = []
    b = []
    for layer in range(len(layers) - 1):
        if layer == len(layers) - 2: #last layer
            w_val = xavier_init(layers[layer], layers[layer + 1])
        else:
            w_val = he_init(layers[layer])
        
        w_layer = np.random.uniform(low=(-1 * w_val), 
                                    high=w_val, 
                                    size=(layers[layer], layers[layer + 1]))
        b_layer = np.zeros((1, layers[layer + 1]))

        w.append(w_layer)
        b.append(b_layer)
    return w, b


# applies relu to all except last
def forward_propagation(x, w, b, dropout=0.0):
    mlp_size = len(w)
    Z = [None] * mlp_size
    A = [None] * mlp_size
    dropout_mask = [None] * mlp_size
    prev_a = None
    keep_prob = 1 - dropout

    for i in range(mlp_size):
        prev_a = A[i - 1] if i !=0 else x 
        
        Z[i] = np.dot(prev_a, w[i]) + b[i]

        # final layer, no dropout
        if i == mlp_size - 1:
            A[i] = sigmoid(Z[i])
            dropout_mask[i] = None 
            continue

        A[i] = leaky_relu(Z[i])
        if dropout == 0.0:
            continue
            
        dropout_mask[i] = np.random.random(A[i].shape) < keep_prob
        A[i] = (A[i] * dropout_mask[i]) / keep_prob

    return Z, A, dropout_mask


# formula recap
# z1 = w1 * x + b1 
# or
# zi = wi * ai-1 + bi
# ai = sig(zi)
# y = label
def back_propagation(x, w, b, z, a, y, dropout_mask, dropout):
    mlp_size = len(w)
    d_z = [None] * mlp_size
    d_w = [None] * mlp_size
    keep_prob = 1 - dropout

    # last layer delta
    d_z[-1] = a[-1] - y
    d_w[-1] = np.dot(a[-2].T, d_z[-1])

    # hidden layer delta, not including the first
    for i in range(-2, -mlp_size, -1):
        d_i_a = np.dot(d_z[i + 1], w[i + 1].T)

        # handle dropout masks
        if dropout_mask[i] is not None:
            d_i_a = d_i_a * dropout_mask[i] / keep_prob
    
        d_z[i] = np.multiply(d_i_a, delta_leaky_relu(z[i]))
        d_w[i] = np.dot(a[i-1].T, d_z[i])

    # first layer
    d_first_a = np.dot(d_z[1], w[1].T)
    if dropout_mask[0] is not None:
        d_first_a = d_first_a * dropout_mask[0] / keep_prob

    d_z[0] = np.multiply(d_first_a, delta_leaky_relu(z[0]))

    #reshape input from 1d array to 2d array column vector 
    d_w[0] = np.dot(x.T, d_z[0])

    # d_z will be identical to d_b
    return d_w, d_z


# not used
def update_param(dw, db, w, b, learning_rate):
    for i in range(len(w)):
        w[i] -= learning_rate * dw[i]
        b[i] -= learning_rate * db[i]

    return w, b

# l2 weight decay implemented also  
class Momentum:
    def __init__(self, w, b, beta=0.9, l2_lambda=0.0):
        self.beta = beta
        self.l2_lambda = l2_lambda
        self.m_w = [np.zeros_like(wi) for wi in w]
        self.m_b = [np.zeros_like(bi) for bi in b]

    # heavy ball alg
    def update(self, dw, db, w, b, learning_rate):
        for i in range(len(w)):

            np.multiply(self.m_w[i], self.beta, out=self.m_w[i])
            np.add(self.m_w[i], dw[i], out=self.m_w[i])
            np.add(self.m_w[i], self.l2_lambda * w[i], out=self.m_w[i])

            np.subtract(w[i], learning_rate * self.m_w[i], out=w[i])

            # bias momentum
            np.multiply(self.m_b[i], self.beta, out=self.m_b[i])
            np.add(self.m_b[i], db[i], out=self.m_b[i])

            np.subtract(b[i], learning_rate * self.m_b[i], out=b[i])

        return w, b


# training loss calculated after
def full_pass(input, label, w, b, learning_rate, batch_size, optimizer, dropout=0.0):
    train_amt = len(input)
    total_batches = math.ceil(train_amt / batch_size)

    # using random index since data is already loaded
    # fancy indexing, for numpy
    index = np.random.permutation(train_amt)

    full_pass_start = time.perf_counter()
    
    for batch_number, start in enumerate(range(0, train_amt, batch_size)):
        batch_index = index[start: (start + batch_size)]
        input_batch = input[batch_index]
        labels_batch = label[batch_index]

        input_batch = augmentation.augment_data(input_batch, 0.5)

        w, b = run_mini_batch(
            input_batch, labels_batch, w, b,
            learning_rate, optimizer, dropout
        )

        print(
            f"\rMini-batch {batch_number + 1}/{total_batches} ",
            end="",
            flush=True
        )

    full_pass_time = time.perf_counter() - full_pass_start

    print(f"\r{colour.CLEAR}", end="")
    print(f"Full pass completed in {full_pass_time:.4f}s")
    return w, b
    


def run_mini_batch(x, label, w, b, learning_rate, optimizer, dropout):
    batch_size = len(x)

    z, a, dropout_mask = forward_propagation(x, w, b, dropout)

    dw, db = back_propagation(x, w, b, z, a, label, dropout_mask, dropout)
    
    for layer in dw:
        np.multiply(layer, 1 / batch_size, out=layer)
    db = [np.mean(layer, axis=0) for layer in db]

    w, b = optimizer.update(dw, db, w, b, learning_rate)

    return w, b


# binary cross entropy
def obtain_loss(labels, preds):
    # prevent breaking log function at 0
    preds = np.clip(preds, 1e-15, 1 - 1e-15)

    term1 = labels * np.log(preds)
    term2 = (1 - labels) * np.log(1 - preds)
    
    loss = -(term1 + term2)
    return np.mean(loss)


def obtain_accuracy(labels, predictions, treshold):
    accuracy = np.mean((predictions >= treshold) == labels)
    return accuracy


# evaluate average loss and accuracy
def evaluate(input, labels, w, b, treshold):
    z, a, dropout_mask = forward_propagation(input, w, b)

    avg_loss = obtain_loss(labels, a[-1])
    accuracy = obtain_accuracy(labels, a[-1], treshold)

    return avg_loss, accuracy


def obtain_prediction(input, w, b, treshold):
    z, a, dropout_mask = forward_propagation(input, w, b)
    predictions = (a[-1] >= treshold)
    
    return predictions
