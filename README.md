# Neural Canvas

[![CI](https://github.com/mqfarooqi1/neural-canvas/actions/workflows/ci.yml/badge.svg)](https://github.com/mqfarooqi1/neural-canvas/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![MIT licence](https://img.shields.io/badge/License-MIT-blue.svg)

Two small machine-learning demos built from first principles, with every step
written out so you can see how it works:

1. **Digit recognizer** — a neural network written from scratch in NumPy.
2. **Semantic space explorer** — a picture of how RAG retrieval chooses
   documents.

---

## 1. Handwritten digit recognition: a neural network from scratch

A two-layer neural network that recognises handwritten digits (0–9), in plain
NumPy — no TensorFlow, no PyTorch. The forward pass, cross-entropy loss,
backpropagation and gradient descent are all written by hand.

It trains in under a second on a laptop CPU and gets **97.5%** (351 of 360) of
the held-out test images right.

```bash
python digit_recognizer.py
```

| Concept | Where |
|---|---|
| Forward pass (linear → ReLU → linear → softmax) | `NeuralNetwork.forward` |
| Cross-entropy loss | `cross_entropy` |
| Backpropagation (chain rule, by hand) | `NeuralNetwork.backward` |
| Mini-batch gradient descent | the training loop in `train` |

The dataset is scikit-learn's bundled 8×8 `digits` set, so nothing is
downloaded and it runs offline.

The backpropagation is checked, not just trusted: a test compares every
gradient the hand-written backward pass produces against a numerical derivative
of the loss.

---

## 2. Semantic space explorer: RAG retrieval, drawn

RAG ("retrieval-augmented generation") finds the documents closest in
*meaning* to a question and hands them to a language model. That meaning space
is normally invisible. This embeds a small library of sentences on five topics,
flattens the space to 2D, and highlights the documents a question retrieves.

```bash
python rag_visual.py              # saves the images, then opens the first
python rag_visual.py --no-show    # saves the images only
```

![Semantic space explorer](visuals/rag_query_1.png)

| In the picture | Meaning |
|---|---|
| Gold star | the question, placed in the same meaning space |
| Bright, large points | documents most similar to the question |
| Dim, small points | documents that aren't |
| Beams | the top three matches, the ones retrieval passes to the model |
| Side bars | the similarity scores, ranked |
| Bottom panel | the exact context the model would receive |

The example questions share almost no words with the documents they match, which
shows this is search by meaning rather than by keyword.

One of them also shows retrieval's main pitfall. *"Tell me about humanity
exploring other worlds"* finds two space documents and then, in third place,
*"Training on more data usually helps a model generalise better"* — at a
similarity of 0.20, well below the others. Top-k retrieval always returns k
results, relevant or not; a low score is the sign that a result is filler, and
real systems set a minimum similarity as well as a k.

Images for every example question are saved to `visuals/`.

---

## Setup

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

The semantic space explorer downloads the all-MiniLM-L6-v2 embedding model on
its first run (about 90 MB, once). It runs through
[fastembed](https://github.com/qdrant/fastembed) on ONNX Runtime, so there is no
PyTorch to install; the vectors are the same as sentence-transformers gives.

### Tests

```bash
pip install -r requirements-dev.txt
pytest                      # everything
pytest -m "not model"       # skip the one that loads the embedding model
```

The tests check the gradients, reproduce the 97.5%, and confirm what each
example question retrieves with the real model, including the filler result
above. CI runs them on Linux, Windows and macOS.

---

Built by [Muhammad Farooqi](https://github.com/mqfarooqi1).
