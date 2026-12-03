# PyTorch Basics

## Hello world

Run the first example:

```bash
python pytorch/01_hello_world.py
```

It creates a tiny linear model and trains it to learn the relationship
`y = 2x + 1`.

## The training loop

A typical PyTorch training step is:

1. **Forward pass**: `predictions = model(inputs)` computes outputs.
2. **Loss**: `loss = criterion(predictions, targets)` measures the error.
3. **Zero gradients**: `optimizer.zero_grad()` clears gradients from the previous step.
4. **Backward pass**: `loss.backward()` computes gradients with autograd.
5. **Optimizer step**: `optimizer.step()` updates the model parameters.

## Important concepts

- **Tensor**: a multidimensional array used for data and model parameters.
- **Model**: an `nn.Module` that defines the forward computation.
- **Forward pass**: the model's `forward()` method converting inputs to outputs.
- **Loss function**: turns prediction quality into a scalar value to minimize.
- **Autograd**: PyTorch's automatic differentiation system.
- **Gradient**: the derivative of the loss with respect to a parameter.
- **Optimizer**: applies gradients to update parameters.
- **Step**: usually means one optimizer update, not an entire training epoch.
- **Epoch**: one pass through the complete training dataset.
- **Batch**: one subset of the training dataset used for a training step.
- **Device**: the CPU or accelerator (for example, Apple Silicon MPS) on which tensors run.
