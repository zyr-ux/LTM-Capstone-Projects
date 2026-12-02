# Day 26 Capstone: Customer-Feedback Intelligence Pipeline

## Overview

This project builds an end-to-end NLP feedback-intelligence pipeline on CPU over 40 offline customer reviews for a fictional gadget store ("Nimbus"), comparing classical NLP, semantic embeddings, and a small open-source LLM.

## Approach

1. **Preprocessing**: Lowercased, stripped punctuation, removed stop words, and preserved both raw text and cleaned tokens.
2. **Classical Baseline**: Trained a `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression` sentiment classifier on a 70/30 stratified split and inspected top positive/negative features.
3. **Semantic Embeddings**: Encoded all 40 reviews with `sentence-transformers/all-MiniLM-L6-v2` (384-dim) for cosine similarity search.
4. **Abstractive Summarization**: Summarized all 21 negative reviews using `google/flan-t5-small`.
5. **Zero-Shot Topic Labeling**: Classified reviews into `shipping`, `battery`, `app/software`, `support`, `build quality`, `price`, or `other` with `google/flan-t5-small`.
6. **Plain-Words Dashboard & Comparison**: Generated a text dashboard and compared all three model families on a mixed review.

## Files

- `day26_capstone.ipynb`: Executed Jupyter notebook with all outputs, comparison answers (A–E), and reflection.
- `README.md`: Project summary and observed results.

## Results

- **Dataset**: 40 reviews (19 positive / 48%, 21 negative / 52%), average 6.7 tokens/review.
- **TF-IDF + Logistic Regression**: `0.417` test accuracy (`n_test=12`).
- **Semantic Search (`all-MiniLM-L6-v2`)**: Retrieved semantically related reviews without shared keywords (e.g., `"the shipping was slow"` matched `"Delivery was five days late..."` at `0.555`).
- **Zero-Shot LLM (`flan-t5-small`)**: Collapsed 38/40 reviews onto `battery`, illustrating the accuracy limits of an 80M-parameter model on unguided zero-shot classification.

## How to Run

```bash
uv run jupyter nbconvert --to notebook --execute --inplace LTM-Capstone-Day-26/day26_capstone.ipynb
```
