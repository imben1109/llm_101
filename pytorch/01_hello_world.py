import torch
from torch import nn


torch.manual_seed(42)

# y = 2x + 1
inputs = torch.arange(10, dtype=torch.float32).unsqueeze(1)
targets = 2 * inputs + 1

model = nn.Linear(in_features=1, out_features=1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("Initial prediction:", model(inputs[:3]).detach().flatten().tolist())

for epoch in range(300):
    # 1. Forward pass
    predictions = model(inputs)

    # 2. Calculate how wrong the predictions are
    loss = criterion(predictions, targets)

    # 3. Clear gradients from the previous training step
    optimizer.zero_grad()

    # 4. Backward pass: calculate gradients
    loss.backward()

    # 5. Update the model parameters
    optimizer.step()

    if epoch == 0 or (epoch + 1) % 50 == 0:
        print(f"epoch={epoch + 1:03d}, loss={loss.item():.6f}")

print("Final prediction:", model(inputs[:3]).detach().flatten().tolist())
print("Expected:", targets[:3].flatten().tolist())

# Inspect the parameters learned by the linear layer
weight = model.weight.detach().item()
bias = model.bias.detach().item()
print(f"Learned equation: y = {weight:.3f}x + {bias:.3f}")
