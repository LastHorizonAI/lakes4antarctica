"""Shared loaders for round-4 scoring: per-arm centre-pixel probabilities on (a) the 886 label-point crops (v1 trusted / held-out points) and (b) the NEW trusted-v2 candidate crops."""
import json, os, glob
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R1 = f"{ROOT}/runs/2026-11-28_ft"; R2 = f"{ROOT}/runs/2026-11-28_r2"; R3 = f"{ROOT}/runs/2026-11-28_r3"; R4 = f"{ROOT}/runs/2026-11-29_r4"
BASELINES = ["moussavi2020", "corr2022", "stokes2019", "ndwiice025", "chudley2026"]
def _j(p): return json.load(open(p))["prob"] if os.path.exists(p) else None
def _merge(*ds):
    out = {}
    for d in ds:
        if d: out.update(d)
    return out
def arm_probs(name):
    """pid -> probability (or 0/1 for rule baselines) over v1/held-out points AND v2 candidates; None if the arm is not available."""
    if name == "A": a, b = _j(f"{R1}/points_A.json"), _j(f"{R4}/v2_A.json")
    elif name in BASELINES: a, b = _j(f"{R2}/baselines/points_{name}.json"), _j(f"{R4}/trusted_v2/baselines/points_{name}.json")
    elif name[:2] in ("r1", "r2", "r3") and name[2] == "_":
        R = {"r1": R1, "r2": R2, "r3": R3}[name[:2]]; k = name[-1]; a, b = _j(f"{R}/points_seed{k}.json"), _j(f"{R4}/v2_{name}.json")
    else: a, b = _j(f"{R4}/points_{name}.json"), _j(f"{R4}/v2_{name}.json")
    if a is None: return None
    return _merge(a, b)
def ens(names, w=None):
    P = [arm_probs(n) for n in names]
    if any(p is None for p in P): return None
    pids = set.intersection(*[set(p) for p in P]); return {k: float(np.mean([p[k] for p in P])) for k in pids}
