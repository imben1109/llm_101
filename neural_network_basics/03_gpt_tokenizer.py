from collections import Counter


def get_pair_counts(tokens):
    pairs = Counter(zip(tokens, tokens[1:]))
    return pairs


def merge_pair(tokens, pair, merge_id):
    merged = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            merged.append(merge_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def train_bpe(text, num_merges):
    tokens = list(text)
    merges = []
    vocab = set(tokens)

    for step in range(num_merges):
        counts = get_pair_counts(tokens)
        if not counts:
            break
        pair = max(counts, key=lambda p: (counts[p], p))
        if counts[pair] < 2:
            break

        merge_id = f"<m{step}>"
        vocab.add(merge_id)
        merges.append((pair, merge_id))
        tokens = merge_pair(tokens, pair, merge_id)
        print(f"step {step + 1}: merge {pair} -> {merge_id}")

    return merges, vocab


def encode(text, merges):
    tokens = list(text)
    for pair, merge_id in merges:
        tokens = merge_pair(tokens, pair, merge_id)
    return tokens


def decode_with_merges(tokens, merges):
    result = list(tokens)
    for pair, merge_id in reversed(merges):
        expanded = []
        for token in result:
            if token == merge_id:
                expanded.extend(pair)
            else:
                expanded.append(token)
        result = expanded
    return "".join(str(token) for token in result)


training_text = "the cat sat on the mat with the hat"
merges, vocab = train_bpe(training_text, num_merges=12)

print("Vocabulary size:", len(vocab))
test_text = "the cat"
encoded = encode(test_text, merges)
decoded = decode_with_merges(encoded, merges)
print("Encode:", test_text, "->", encoded)
print("Decode:", encoded, "->", decoded)
