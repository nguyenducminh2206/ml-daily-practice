# Curriculum

Assumes you already know Python, NumPy, pandas and scikit-learn as a user.
The point here is the layer underneath: implement the core ideas of ML, DL and
ML/AI engineering yourself, the way ML engineer interviews and real systems need.

Each week has a theme. Mon to Sat build up from the basic idea of that theme to the
harder parts; Sunday is review (the week's ideas again, in new variations).
Each day has 3 to 4 exercises, checked by pytest. Allowed tools are stated per day
(usually NumPy only; PyTorch from week 5).

| Week | Theme | What you implement |
|------|-------|--------------------|
| 1 | Linear models from scratch | scaling without leakage, MSE gradients, gradient descent, ridge, logistic regression, softmax regression, L1/L2, numerical gradient checks |
| 2 | Evaluation done right | confusion matrix, ROC-AUC and PR-AUC from scratch, calibration, k-fold and stratified/grouped/time-series CV, leakage traps, bootstrap confidence intervals |
| 3 | Classical ML internals | kNN (vectorized distances), decision tree splits (Gini/entropy), a small tree, bagging/random forest, gradient boosting with stumps, k-means++, PCA via SVD |
| 4 | Neural nets from scratch | activations, stable softmax + cross-entropy, backprop for an MLP, weight init, SGD/momentum/Adam, dropout, batch norm, gradient checking |
| 5 | PyTorch for real | tensors and broadcasting, autograd, `nn.Module`, a clean training loop, `Dataset`/`DataLoader`, overfit-one-batch debugging, schedulers, checkpoints, seeding |
| 6 | CNNs and sequences | conv2d and pooling from scratch, receptive fields, residual blocks, RNN/LSTM cells, embeddings, padding and masking |
| 7 | Transformers | scaled dot-product attention, multi-head attention, causal masks, positional encodings, layer norm, a transformer block, a tiny GPT, KV cache |
| 8 | LLM internals | BPE tokenizer, sampling (temperature, top-k, top-p), beam search, perplexity, LoRA, quantization basics |
| 9 | Retrieval and RAG | embeddings and cosine search, chunking, BM25, hybrid search, reranking, recall@k / MRR / nDCG, a RAG pipeline |
| 10 | LLM application engineering | structured outputs and validation, tool-calling loop, retries and backoff, caching, an eval harness, LLM-as-judge, guardrails |
| 11 | MLOps | reproducibility, config management, experiment tracking, model registry and versioning, FastAPI serving, batch vs online inference, drift (PSI, KS) |
| 12 | Performance and scale | profiling, vectorization, memory, mixed precision, ONNX export, batching and latency, data/model parallelism concepts |
| 13+ | Capstones and ML system design | end-to-end projects (recommender, RAG assistant, fraud model) and system-design style exercises |

Difficulty adapts: tell Claude in the project thread when a day is too easy or too hard.
