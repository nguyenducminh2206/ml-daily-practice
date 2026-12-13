# ML daily practice

Daily Python exercises aimed at ML engineer and AI engineer skills. A new day
lands every morning with a few small exercises (about 20 to 40 minutes total),
each checked by pytest. It starts from Python basics and builds up to ML, deep
learning and AI engineering: see [CURRICULUM.md](CURRICULUM.md).

## Setup (once)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # just pytest for now; numpy/pandas come in later phases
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

Difficulty starts at the very beginning and adjusts to feedback.
