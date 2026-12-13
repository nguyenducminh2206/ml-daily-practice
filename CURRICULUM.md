# Curriculum

One "day" = one folder in `days/`. Starts from zero and builds up step by step:
Python basics → Python for data → NumPy → pandas → math & stats → ML → deep learning → AI engineering.
Every 7th day (Sundays) is a review day: new variations of that week's exercises, no new topics.

Each day has 2 to 4 short exercises. Level rises slowly inside each phase.
If a day feels too hard, the next day repeats the idea with more help instead of moving on.

## Phase 1: Python basics (days 1-21)
| Day | Topic |
|-----|-------|
| 1 | Variables, numbers, arithmetic, your first functions (`def`, `return`) |
| 2 | Strings: indexing, slicing, methods, f-strings |
| 3 | Booleans and conditionals (`if` / `elif` / `else`) |
| 4 | Loops: `for`, `while`, `range` |
| 5 | Lists: create, index, slice, append, `len`, `sum`, `min`, `max` |
| 6 | Lists 2: sorting, searching, lists of lists (a matrix as nested lists) |
| 7 | Review (week 1) |
| 8 | Dictionaries: counting, lookups, grouping |
| 9 | Tuples and sets |
| 10 | List / dict / set comprehensions |
| 11 | Functions in depth: default args, keyword args, `*args` / `**kwargs`, scope |
| 12 | Errors and exceptions: `try` / `except` / `raise` |
| 13 | Files: text, CSV and JSON |
| 14 | Review (week 2) |
| 15 | Classes and objects |
| 16 | Modules and the standard library (`math`, `random`, `statistics`, `collections`) |
| 17 | Iterators and generators |
| 18 | `sorted` with `key`, `lambda`, `map`, `filter`, `zip`, `enumerate` |
| 19 | Type hints and dataclasses |
| 20 | Mini project: grade report from a CSV file |
| 21 | Review (week 3) |

## Phase 2: Python for data (days 22-28)
Recursion; `collections` and `itertools`; writing your own pytest tests; plain-Python ML utilities
(accuracy/precision/recall/F1, a seeded train/test split, a mini-batch generator); mini project; review.

## Phase 3: NumPy (days 29-42)
Arrays and dtypes, indexing and slicing, boolean masks, vectorized math, aggregations with `axis`,
broadcasting, reshaping and stacking, random numbers, linear algebra (`@`, `dot`), normalization,
distance matrices, one-hot encoding; reviews on days 35 and 42.

## Phase 4: pandas (days 43-56)
Series and DataFrame, selecting with `loc`/`iloc`, filtering, missing values, `apply` and vectorized
columns, `groupby` and aggregation, `merge`/`join`, reshaping (`pivot`, `melt`), dates and time series,
reading messy CSVs, a data-cleaning mini project; reviews on days 49 and 56.

## Phase 5: Math and statistics for ML (days 57-63)
Mean, variance, std, correlation; probability and distributions; vectors, matrices and dot products;
derivatives and gradients; gradient descent on a 1-D function; review.

## Phase 6: Machine learning (days 64-84)
Linear regression from scratch, gradient descent, loss functions, logistic regression, kNN,
decision trees, evaluation and cross-validation, overfitting and regularization, feature scaling and
encoding, scikit-learn pipelines, k-means, PCA, an end-to-end ML project; reviews every 7th day.

## Phase 7: Deep learning (days 85-105)
A neuron and activations in NumPy, forward pass, softmax and cross-entropy, backpropagation by hand,
an MLP from scratch, PyTorch tensors and autograd, `nn.Module`, training loops, `Dataset`/`DataLoader`,
CNNs, sequence models, attention and a tiny transformer block; reviews every 7th day.

## Phase 8: AI engineering (days 106+)
Tokenization, embeddings and cosine similarity, vector search, text chunking, a RAG pipeline,
calling an LLM API, prompt and output evaluation, serving a model with FastAPI, experiment tracking,
testing and packaging ML code, Docker basics; reviews every 7th day.
