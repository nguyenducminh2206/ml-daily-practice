"""Loads an exercise module: your version by default, the reference solution with PRACTICE_SOLUTIONS=1."""
import importlib
import os


def load(day: str, name: str):
    pkg = "solutions" if os.environ.get("PRACTICE_SOLUTIONS") == "1" else "days"
    return importlib.import_module(f"{pkg}.{day}.{name}")
