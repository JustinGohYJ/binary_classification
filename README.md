# What food is that?

A binary-classification neural network using a multilayer perceptron (MLP) to classify an image as pizza or not pizza.

## Image input and network architecture

A convolutional neural network (CNN) is generally more suitable for image data. This project uses a multilayer perceptron (MLP) as a simpler implementation.

Each image is resized to $64 \times 64$ pixels. The red, green, and blue values provide $64 \times 64 \times 3 = 12{,}288$ input features. The network architecture is **12,288 → 100 → 64 → 1**: two hidden layers of 100 and 64 units, followed by one sigmoid output.

## Mini-batch training and optimizer

Training uses mini-batches of 32 samples. Each batch computes per-sample losses and gradients, averages its gradients, then updates the parameters once. The final batch may contain fewer than 32 samples. The plotted batch loss is measured before that batch's update.

Parameters are updated with momentum (default $\beta=0.9$). For each weight or bias $p$, the velocity and parameter update are:

$$
v_t = \beta v_{t-1} + \nabla_p L,\qquad p_t = p_{t-1} - \alpha v_t
$$

The configured learning rate is $\alpha=0.001$.

## Validation confusion matrix

After training, the validation predictions are plotted in a confusion matrix with actual classes as rows and predicted classes as columns.

## Weight initialization

Hidden-layer weights use He-style uniform initialization with bounds $\pm\sqrt{6/n_{\text{in}}}$. The output-layer weights use Xavier uniform initialization with bounds $\pm\sqrt{6/(n_{\text{in}}+n_{\text{out}})}$. Biases are initialized to zero.

## Forward propagation

For each layer $i$, the affine transformation is:

$$
Z_i = A_{i-1}W_i + b_i,\qquad A_0=X
$$

The hidden layers use ReLU and the final layer uses sigmoid:

$$
\operatorname{ReLU}(z)=\max(0,z),\qquad
\sigma(z)=\frac{1}{1+e^{-z}}
$$

Thus $A_i=\operatorname{ReLU}(Z_i)$ for hidden layers, and $A_L=\sigma(Z_L)$ for the output. An output greater than 0.5 is classified as pizza; otherwise, it is classified as not pizza.

## Loss

Binary cross-entropy measures the difference between the prediction and true label:

$$
L = -\left[y\ln(A_L) + (1-y)\ln(1-A_L)\right]
$$

Here, $y=0$ represents not pizza and $y=1$ represents pizza.

## Backpropagation

For sigmoid output with binary cross-entropy, the output-layer error is $\delta_L=A_L-y$. Hidden-layer errors use the ReLU derivative $\operatorname{ReLU}'(z)=1$ for $z>0$ and $0$ otherwise:

$$
\delta_i = (\delta_{i+1}W_{i+1}^{T})\odot\operatorname{ReLU}'(Z_i)
$$

For a batch, the implementation averages the per-sample gradients. For a layer whose input activations are $A_{i-1}$:

$$
\nabla_{W_i}L=A_{i-1}^{T}\delta_i,\qquad
\nabla_{b_i}L=\delta_i
$$

## Test-image predictions

After training, `untrained.py` restores the best-validation weights and passes the `test_images` folder to the module-level `write_prediction(folder_path)` helper. It iterates over the folder, skips non-images using `data.valid_image`, resizes valid images to 64 × 64, and prints one `filename: pizza` or `filename: not pizza` line per image.
