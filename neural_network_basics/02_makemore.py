import torch


torch.manual_seed(42)

names = ["emma", "olivia", "ava", "isabella", "sophia", "mia", "charlotte"]
text = "".join(names)
chars = sorted(set(text))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

# Add a start/end character. Each name is represented as ".emma."
chars = ["."] + chars
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)

# Count observed bigrams.
counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float32)
for name in names:
    sample = "." + name + "."
    for ch1, ch2 in zip(sample, sample[1:]):
        counts[stoi[ch1], stoi[ch2]] += 1

# With no hidden layer, the smoothed count table directly gives probabilities.
probs = (counts + 1).float()
probs /= probs.sum(dim=1, keepdim=True)

print("Vocabulary:", "".join(chars))
print("Example probabilities after 'e':")
e = stoi["e"]
for i in probs[e].argsort(descending=True)[:5]:
    if probs[e, i] > 0:
        print(f"  e -> {itos[i.item()]}: {probs[e, i].item():.3f}")

# Generate four names.
print("Generated names:")
for _ in range(4):
    context = stoi["."]
    result = []
    for _ in range(20):
        context = torch.multinomial(probs[context], num_samples=1).item()
        ch = itos[context]
        if ch == ".":
            break
        result.append(ch)
    print("".join(result))
