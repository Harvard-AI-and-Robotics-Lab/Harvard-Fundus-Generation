# Source from a script in a subfolder:  . "$(dirname "${BASH_SOURCE[0]}")/../hfg_paths.sh"
# REPO  this repository.   WORK  working directory (data, weights, outputs); default <repo>/work, override with HFG_WORK.
# PY / TORCHRUN  interpreter and launcher of the active environment; override with PYTHON / TORCHRUN.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=$(mkdir -p "${HFG_WORK:-$REPO/work}" && cd "${HFG_WORK:-$REPO/work}" && pwd)
PY=${PYTHON:-python}; TORCHRUN=${TORCHRUN:-torchrun}
export HFG_WORK=$WORK PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
