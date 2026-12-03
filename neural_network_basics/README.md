# Neural Network Basics

Three short examples that build intuition before moving to larger language-model
implementations:

1. **Micrograd**: a tiny scalar autograd engine.
2. **makemore**: a character-level bigram language model.
3. **GPT tokenizer**: a minimal byte-pair encoding (BPE) implementation.

Run the examples from the repository root:

```bash
python neural_network_basics/01_micrograd.py
python neural_network_basics/02_makemore.py
python neural_network_basics/03_gpt_tokenizer.py
```

The examples use only Python's standard library except for makemore, which uses
PyTorch (`torch>=2.0`).

## 1. Micrograd

Micrograd demonstrates the core mechanics of automatic differentiation with
scalar `Value` objects. Operations build a computational graph; `backward()`
walks that graph in reverse and applies the chain rule.

Concepts:

- Forward pass
- Computational graph
- Local derivative
- Backward pass
- Chain rule
- Gradient

## 2. makemore

makemore-style character modeling predicts the next character from the previous
character. Its table of logits can be viewed as a tiny neural network with no
hidden layer.

The model learns probabilities from a training string, then generates a new
string with the same character distribution.

Concepts:

- Character vocabulary
- Context
- Cross-entropy loss
- Softmax
- Sampling

## 3. GPT tokenizer

GPT-family tokenizers commonly use byte-pair encoding (BPE). BPE starts with
small units and repeatedly merges the most frequent adjacent pair.

This example implements a deliberately small and readable BPE workflow:

1. Split text into characters.
2. Count adjacent pairs.
3. Merge the highest-frequency pair.
4. Repeat for a chosen number of merges.
5. Encode and decode text with the learned merge rules.
