"""src package — voice cloning search utilities.

Adds the starter/ directory to sys.path so that synth.py and similarity.py
can be imported from any working directory.
"""
import os
import sys

# Resolve paths relative to this package
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_HANDOUT_DIR = os.path.dirname(_SRC_DIR)
_STARTER_DIR = os.path.join(_HANDOUT_DIR, "starter")

# Make starter/ importable (synth, similarity)
if _STARTER_DIR not in sys.path:
    sys.path.insert(0, _STARTER_DIR)

# Ensure kokoro_assets/ is discoverable
os.environ.setdefault("KOKORO_DIR", os.path.join(_HANDOUT_DIR, "kokoro_assets"))

REFERENCE_DIR = os.path.join(_HANDOUT_DIR, "reference")
RUNS_DIR = os.path.join(_HANDOUT_DIR, "runs")
