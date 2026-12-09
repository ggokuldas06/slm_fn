import os

# Unit tests never write to the real dashboard; test_tracking.py opts in explicitly with its own temp dir.
os.environ.setdefault("SLM_TRACKING_BACKEND", "none")
