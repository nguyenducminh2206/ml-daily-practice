# ML daily practice

Daily exercises for ML engineer and AI engineer skills. A new day lands every
morning with 3 to 4 exercises (about 45 to 60 minutes), each checked by pytest.
You implement the fundamentals of ML, deep learning, transformers, RAG and MLOps
yourself, from the basic idea up: see [CURRICULUM.md](CURRICULUM.md).

## Setup (once)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pytest + numpy (torch added in week 5)
```

## Daily loop
1. `git pull` to get today's day folder, e.g. `days/day_002/`.
2. Read `days/day_XXX/README.md`, then fill in each `exN_*.py`. Hints are in the docstrings.
3. Run the tests:
   ```bash
   pytest days/day_XXX                 # whole day
   pytest days/day_XXX -k ex1          # one exercise
   ```
4. Log the day in `progress.md`, then compare with `solutions/day_XXX/`.

To check the reference solutions themselves: `PRACTICE_SOLUTIONS=1 pytest days/day_XXX`.

