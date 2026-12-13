## Complexity measures

Let $X$ denote a feature (a shape or a background pattern, rendered as a 64x64 image) and $Y$ the label (one of 3 classes). We consider four distinct operationalizations of "complexity," two of which are specific to a bounded observer model $V$.

### 1. Sample complexity ([Shalev-Shwartz & Ben-David, 2014](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/))

The number of labeled examples a learning algorithm needs to reach a target accuracy on $X \to Y$ alone, with the feature isolated from everything else in the task.

$$N^*(X) = \min \{ N : \text{acc}_N \ge \tau \}$$

where $\text{acc}_N$ is test accuracy after training on $N$ examples per class, and $\tau = 0.9$ in this project. We sweep $N \in \{2, 5, 10, 20, 50, 100, 200, 400\}$, train a fresh model from scratch at each $N$, and report the smallest $N$ crossing the threshold (or "None" if it never does within the swept range). Lower $N^*$ means the feature is easier to learn.

### 2. Raw MDL (compression-based Kolmogorov complexity proxy)

The number of bits needed to describe the image itself under a fixed, general-purpose lossless codec:

$$\text{MDL}_{\text{raw}}(X) = 8 \cdot |\text{zlib.compress}(\text{bytes}(X))|$$

This never involves $Y$ or any model: it is purely a property of the pixel data. It is the standard practical stand-in for Kolmogorov complexity (shorter compressed representation, lower complexity).

### 3. V-information ([Xu et al., 2020](https://arxiv.org/abs/2002.10689); [An et al., 2024](https://arxiv.org/abs/2407.06076))

For a bounded model family $V$ (a specific, capacity-limited hypothesis class, not an unbounded Bayes-optimal predictor),

$$I_V(X \to Y) = H_V(Y) - H_V(Y \mid X)$$

$$H_V(Y) = \inf_{f \in V} \mathbb{E}\left[-\log_2 f(Y)\right], \qquad H_V(Y \mid X) = \inf_{f \in V} \mathbb{E}\left[-\log_2 f(Y \mid X)\right]$$

$H_V(Y)$ is the best achievable loss with no input at all (we estimate it by training $V$ on a constant/blank input, rather than assuming the closed-form $\log_2 K$, so it reflects what $V$ can actually achieve, not an idealized bound). $H_V(Y\mid X)$ is the best achievable loss given the real input. We compute $I_V$ across a capacity hierarchy of four families $V$:

- `linear`: logistic regression on downsampled pixels, solved exactly via a convex solver (L-BFGS).
- `mlp`: one hidden layer, still no spatial structure.
- `local_cnn`: a single conv layer restricted to a small, fixed central patch of the image, structurally unable to aggregate information from outside that patch.
- `full_cnn`: a small CNN with global receptive field (the main production architecture used throughout, `SmallCNN`, 286K parameters).

Both $H_V(Y)$ and $H_V(Y|X)$ are estimated with early stopping on a held-out validation split, and evaluated on a third, held-out test split, so the estimate reflects the family's best achievable loss rather than an arbitrary fixed training budget.

### 4. Prequential (online) MDL (Rissanen; [Voita & Titov, 2020](https://arxiv.org/abs/2003.12298))

The number of bits needed to transmit the labels $Y$ to a receiver who already has $X$, using a model that is refit as more labeled examples are revealed:

$$L = \sum_{i=1}^{N} -\log_2 P_{\theta_{i-1}}(y_i \mid x_i)$$

where $\theta_{i-1}$ is fit only on examples seen before step $i$. In practice we use the standard block approximation: split $N$ examples into increasing blocks (the same $\{2, 5, 10, 20, 50, 100, 200, 400\}$ schedule as sample complexity), train a fresh model on each prefix, and charge the cross-entropy loss on the next, unseen block. The very first block (before any training data exists) is charged at the uninformed uniform rate, $\log_2 K$ bits/example. Unlike raw MDL, this is a genuine function-complexity measure: it is literally the cost, in bits, of learning to predict $Y$ from $X$ online, and it depends on both $X$, $Y$, and the model class doing the learning, not on $X$ alone.

---

One clarifying point: raw MDL is the only one of the four that is independent of any model or label. Sample complexity, V-information, and prequential MDL are all defined relative to an observer (a model class $V$, which in the sample-complexity and prequential-MDL scripts is fixed to `full_cnn` unless stated otherwise). This matters later when discussing why `p_c` turns out to depend on which architecture is actually trained.
