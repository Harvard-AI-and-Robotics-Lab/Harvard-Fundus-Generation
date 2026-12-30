"""Locations used by every script. Nothing here is machine-specific.

REPO  this repository.
WORK  the working directory that holds data, model weights and outputs. Default: <repo>/work. Set HFG_WORK to use another place.
Both end with "/". The layout expected under WORK is described in the README ("Working directory")."""
import os, sys

REPO = os.path.dirname(os.path.abspath(__file__)) + "/"
WORK = os.path.abspath(os.environ.get("HFG_WORK", REPO + "work")) + "/"
for _d in ("lib", "generator"):
    if REPO + _d not in sys.path: sys.path.append(REPO + _d)
