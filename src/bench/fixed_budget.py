"""Train experiment models with an explicit, reusable mini-batch schedule."""

import numpy as np

from mlp import optim

SEEDS = (0, 1, 2, 3, 4)
BATCH_SEED_SALT = 4330


def batch_schedule(n_samples, batch_size, updates, seed):
    """Shuffle once per epoch with a batch RNG independent of model initialization."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, BATCH_SEED_SALT]))
    batches_per_epoch = (n_samples + batch_size - 1) // batch_size
    epochs = (updates + batches_per_epoch - 1) // batches_per_epoch
    batches = []
    for _ in range(epochs):
        order = rng.permutation(n_samples)
        batches.extend(order[start : start + batch_size] for start in range(0, n_samples, batch_size))
    return batches[:updates]


def train_fixed_budget(model, X, y, batches, checkpoints, evaluate):
    """Update a built MLP with a fresh optimizer and evaluate it at fixed steps."""
    optimizer = optim.get(model.optimizer, model.lr, model.momentum)
    params = model._params()
    history = [evaluate(model)]
    for update, indices in enumerate(batches, start=1):
        model._loss_and_grads(X[indices], y[indices])
        gradients = [g for layer in model.layers_ for g in (layer.dW, layer.db)]
        optimizer.step(params, gradients)
        if update in checkpoints:
            history.append(evaluate(model))
    return history
