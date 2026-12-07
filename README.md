# Pizza / Not-Pizza Classifier

A binary image classifier implemented as a NumPy multilayer perceptron (MLP). It predicts pizza (`1`) or not pizza (`0`).

## Usage

### Dependencies

Install the third-party Python packages from the project root:

```sh
python -m pip install numpy Pillow kagglehub matplotlib scikit-learn
```

The project also uses Tkinter for the saved-model file picker; it is included with many Python installations but may need to be installed separately on Linux.

Run commands from the project root so dataset, model, and plot paths resolve correctly:

```sh
python pizza_detector.py train
python pizza_detector.py run
```

- `train` downloads/prepares the dataset, asks for train/validation/test percentages, epoch count, learning rate, and a graph title, trains the network, reports validation/test metrics, and plots the loss curves and test confusion matrix. When training ends, it asks whether to save the best-validation model under `saved_models/`.
- `run` opens a file picker rooted at `saved_models/` to select a saved `.npz` model. Then enter an image or folder path at the prompt; enter `exit` to quit.
- Any other command is rejected. Supporting modules and `anomalous_images.txt` are in `src/`.

Training uses 32-image mini-batches, a 0.5 data augmentation ratio, dropout 0.4, momentum coefficient $\beta=0.9$, and L2 coefficient $\lambda=10^{-3}$. The learning rate is entered at launch (accepted range 0.0001–0.01); the prediction threshold is 0.5.

## Input and architecture

Images are converted to RGB, resized to $64\times64$, flattened, and scaled to $[0,1]$. Each example therefore has $64\cdot64\cdot3=12{,}288$ features. The layer widths are:

$$
12{,}288 \rightarrow 175 \rightarrow 80 \rightarrow 1.
$$

The first two layers are hidden layers; the final single unit produces the pizza probability. A probability at least 0.5 is classified as pizza; otherwise it is not pizza.

## Activations and initialization

For hidden-layer pre-activation $z$, the network uses leaky ReLU with negative slope 0.01:

$$
\mathrm{LReLU}(z)=\max(0.01z,z),\qquad \mathrm{LReLU}'(z)=1\text{ if }z>0,\qquad \mathrm{LReLU}'(z)=0.01\text{ if }z\leq0.
$$

The output uses sigmoid (implemented as the equivalent tanh expression):

$$
\sigma(z)=\frac{1}{1+e^{-z}},\qquad
\sigma'(z)=\sigma(z)(1-\sigma(z)).
$$

Hidden-layer weights use He uniform initialization, chosen for leaky-ReLU hidden activations. The sigmoid output layer uses Xavier uniform initialization. For a layer with fan-in $n_{in}$ and fan-out $n_{out}$:

$$
W_{hidden}\sim U\left(-\sqrt{\frac{6}{n_{in}}},\sqrt{\frac{6}{n_{in}}}\right),\qquad
W_{output}\sim U\left(-\sqrt{\frac{6}{n_{in}+n_{out}}},\sqrt{\frac{6}{n_{in}+n_{out}}}\right).
$$

All biases start at zero.

## Forward propagation

For layer $l$, with input batch $A^{(0)}=X$, weights $W^{(l)}$, and biases $b^{(l)}$ (broadcast across the batch):

$$
Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}.
$$

For hidden layers, $A^{(l)}=H^{(l)}=\mathrm{LReLU}(Z^{(l)})$ when $l<L$. For the output layer, $A^{(L)}=\sigma(Z^{(L)})$. During training, dropout is applied to hidden activations; the output layer is not dropped. Dropout is disabled for inference and evaluation.



## Binary cross-entropy

For label $y\in\{0,1\}$ and output probability $a$, binary cross-entropy is:

$$
\ell(y,a)=-\left[y\log(a)+(1-y)\log(1-a)\right].
$$

The implementation clips probabilities to $[10^{-15},1-10^{-15}]$ before taking logarithms, then averages loss over all examples. With sigmoid output and this loss, the output-layer pre-activation delta simplifies by the chain rule to $\delta^{(L)}=a-y$.

## Backpropagation and parameter gradients

For a layer parameter $\theta\in\{W^{(l)},b^{(l)}\}$, backpropagation applies the chain rule in three stages, summing over units $j$ in that layer:

$$
\frac{\partial\ell}{\partial\theta}=\sum_j\frac{\partial\ell}{\partial A_j^{(l)}}\frac{\partial A_j^{(l)}}{\partial Z_j^{(l)}}\frac{\partial Z_j^{(l)}}{\partial\theta}.
$$

The middle factor is the activation derivative (including the dropout mask and scale when training with dropout); the final factor gives the affine-layer weight or bias derivative. Define the pre-activation delta as:

$$
\delta^{(l)}\equiv\frac{\partial\ell}{\partial Z^{(l)}}=\frac{\partial\ell}{\partial A^{(l)}}\odot\frac{\partial A^{(l)}}{\partial Z^{(l)}}.
$$

For the last layer, let $a=A^{(L)}=\sigma(z)$ and use binary cross-entropy:

$$
\frac{\partial\ell}{\partial a}
=-\frac{y}{a}+\frac{1-y}{1-a},
\qquad
\frac{\partial a}{\partial z}=a(1-a).
$$

Multiplying these chain-rule factors shows the cancellation explicitly:

$$
\begin{aligned}
\delta^{(L)}
&=\frac{\partial\ell}{\partial a}\frac{\partial a}{\partial z}\\
&=\left(-\frac{y}{a}+\frac{1-y}{1-a}\right)a(1-a)\\
&=-y(1-a)+(1-y)a\\
&=a-y.
\end{aligned}
$$

For a hidden layer, chain through the next affine layer, then the current activation. Where dropout is applied, include the derivative of its masked, scaled activation:

$$
\frac{\partial\ell}{\partial A^{(l)}}=\delta^{(l+1)}(W^{(l+1)})^T,\qquad \delta^{(l)}=\left(\delta^{(l+1)}(W^{(l+1)})^T\right)\odot\mathrm{LReLU}'(Z^{(l)})\odot\frac{M^{(l)}}{q},\quad q=1-p.
$$

Without dropout, omit $M^{(l)}/q$. For $Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}$, the affine derivatives are $\partial Z^{(l)}/\partial W^{(l)}=A^{(l-1)}$ and $\partial Z^{(l)}/\partial b^{(l)}=1$. Across a batch of $m$ examples, this yields:

$$
\nabla_{W^{(l)}}L=\frac{(A^{(l-1)})^T\delta^{(l)}}{m},\qquad
\nabla_{b^{(l)}}L=\frac{1}{m}\sum_{i=1}^{m}\delta_i^{(l)}.
$$

The implementation sums weight-gradient contributions, scales them by $1/m$, and averages bias gradients over the batch.

## Parameter updates and momentum

The basic gradient-descent update for a parameter $\theta$ is:

$$
\theta_t=\theta_{t-1}-\alpha\nabla_{\theta}L_t,
$$

where $\alpha$ is the learning rate. The implemented heavy-ball momentum accumulates the current gradient with the previous velocity, then steps against that velocity:

$$
v_t=\beta v_{t-1}+g_t,\qquad \theta_t=\theta_{t-1}-\alpha v_t.
$$

Here $\beta=0.9$. Weights use $g_t=\nabla_W L+\lambda W$; biases use $g_t=\nabla_b L$ without L2 regularization. The velocity arrays persist across mini-batches and epochs.

### Stochastic gradient descent

Stochastic gradient descent (SGD) updates parameters using a gradient estimated from a small subset of training examples rather than computing the gradient over the entire training set for every update. This program uses the mini-batch form of SGD: at the start of each epoch it shuffles training examples, processes batches of 32 (or the smaller remainder batch), averages each batch's gradients, then performs one parameter update. The next epoch reshuffles the training examples. Momentum and L2 regularization modify those mini-batch updates as described below; the separate basic SGD code example from ChatGPT was not used in this program.

## Overfitting countermeasures

### Dropout masks

Training uses dropout probability $p=0.4$ on the two hidden activations. For each activation, independently draw a random value and retain it when it is below $q=1-p$. The retained activations are scaled during training (inverted dropout):

$$
M=\mathbf{1}[U\lt q],\qquad A_{\mathrm{drop}}=H\odot\frac{M}{q}.
$$

The same mask and scaling are applied to the corresponding hidden-layer gradient during backpropagation. The output layer is never dropped; evaluation and prediction run without dropout.

### L2 weight regularization

For each mini-batch, L2 regularization adds a penalty on weights (not biases) to the data loss:

$$
L_{\mathrm{reg}}=L_{\mathrm{data}}+\frac{\lambda}{2}\sum_{l=1}^{L}\sum_{i,j}\left(W_{ij}^{(l)}\right)^2.
$$

For a single weight, differentiating the quadratic penalty gives:

$$
\frac{\partial}{\partial W}\left(\frac{\lambda}{2}W^2\right)=\lambda W.
$$

Applying this elementwise to every weight matrix gives the L2 gradient term $\lambda W^{(l)}$.

Its gradients are:

$$
\nabla_{W^{(l)}}L_{\mathrm{reg}}=\nabla_{W^{(l)}}L_{\mathrm{data}}+\lambda W^{(l)},\qquad \nabla_{b^{(l)}}L_{\mathrm{reg}}=\nabla_{b^{(l)}}L_{\mathrm{data}}.
$$

With the heavy-ball optimizer, the regularized gradients enter the weight velocity, while the bias velocity uses only its data-gradient:

$$
\begin{aligned}
v_{W,t}^{(l)}
&=\beta v_{W,t-1}^{(l)}
+\nabla_{W^{(l)}}L_{\mathrm{data}}
+\lambda W^{(l)},&
W_t^{(l)}
&=W_{t-1}^{(l)}-\alpha v_{W,t}^{(l)},\\
v_{b,t}^{(l)}
&=\beta v_{b,t-1}^{(l)}
+\nabla_{b^{(l)}}L_{\mathrm{data}},&
b_t^{(l)}
&=b_{t-1}^{(l)}-\alpha v_{b,t}^{(l)}.
\end{aligned}
$$

The configured value is $\lambda=10^{-3}$.

### Data augmentation

For each mini-batch of size $m$, the first $k=\lfloor0.5m\rfloor$ examples are reshaped to RGB images $X\in[0,1]^{k\times64\times64\times3}$. One transform is assigned to each selected image, in roughly equal thirds, using random values $r_i\sim U[0,1)$:

$$
\begin{aligned}
r_i<0.33 &: \text{horizontal mirror},\\
0.33\leq r_i<0.67 &: \text{brightness adjustment},\\
r_i\geq0.67 &: \text{contrast adjustment}.
\end{aligned}
$$

For a mirrored image, reverse the pixel order along the width axis:

$$
X'_{i,h,w,c}=X_{i,h,63-w,c}.
$$

For brightness, sample an independent per-image multiplier $s_i\sim U[0.8,1.2]$, multiply every RGB pixel by it, and clip to the valid range:

$$
X'_{i,h,w,c}=\mathrm{clip}\left(s_iX_{i,h,w,c},0,1\right).
$$

For contrast, first compute that image's mean across height, width, and color channels:

$$
\mu_i=\frac{1}{64\cdot64\cdot3}\sum_{h,w,c}X_{i,h,w,c}.
$$

Then sample an independent $t_i\sim U[0.8,1.2]$, scale each pixel's deviation from the image mean, and clip:

$$
X'_{i,h,w,c}
:=\mathrm{clip}\left(\mu_i+t_i(X_{i,h,w,c}-\mu_i),0,1\right).
$$

Images not selected in the first $k$ examples are unchanged. The three transforms apply to disjoint groups; all calculations use the RGB pixel values scaled to $[0,1]$.

## Speed techniques

### Vectorization

Each mini-batch is stacked into a 2D array: examples are rows, features are columns. For a batch of $m$ images, the input is $X\in\mathbb{R}^{m\times12{,}288}$. The batch dimension counts examples; it does not add features to an image. One matrix multiplication applies a layer to every example:

$$
Z=XW+b,\qquad (m\times n_{in})(n_{in}\times n_{out})+(1\times n_{out})=m\times n_{out}.
$$

NumPy broadcasts the bias row across all $m$ examples. The same operation applies to each layer, so a whole batch passes through the network without a Python loop over examples. NumPy performs the elementwise activations and loss over those arrays.

Backpropagation combines the batch axis with matrix multiplication. Each row of $\delta$ contains one example's layer error; multiplying by the transposed previous activations adds that example's contribution to each weight gradient:

$$
\nabla_W L=\frac{A^T\delta}{m},\qquad \nabla_b L=\frac{1}{m}\sum_{i=1}^{m}\delta_i.
$$

Dividing by $m$ averages per-example gradient contributions, not input dimensions. The last, smaller batch is averaged by its actual size.

### Threaded image loading

`ThreadPoolExecutor` loads and converts batch images concurrently, using up to the available CPU thread count.

### In-place optimizer operations

NumPy `out=` updates scale and accumulate velocity arrays and update weights/biases in place, reusing their allocated storage.

## Training evaluation

Each epoch reports training and validation loss/accuracy. The model weights with the lowest validation loss are retained; after training, those weights are evaluated on the held-out test split. The program plots training/validation loss and a test confusion matrix (actual classes as rows, predicted classes as columns).

## AI assistance and acknowledgements

Some project content was developed with AI assistance, using information and direction supplied by the author. GPT-6-Luna was used through the OMP harness for code/documentation assistance and sanity checks before potentially disruptive runs; these checks are guidance, not proof that code is safe. GPT-6-Luna and ChatGPT were also used through a web browser for:

- Ideas for horizontal-mirroring and contrast-adjustment augmentation, and a suggestion to change the hidden-layer activation.
- Explanations and help with backpropagation, momentum, and L2 weight regularization.
- A basic SGD code example from ChatGPT; that code was not used in the program.
- GPT-6-Luna-generated performance-counter optimization code, used only for testing and not included in the program.

The dropout-mask algorithm was informed by [this video](https://youtu.be/D8PJAL-MZv8).

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE) for the complete terms.
