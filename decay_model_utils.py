"""Shared decay curves, Frozen inputs, plotting/runtime imports and summaries."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("JAX_ENABLE_X64", "true")

import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from scipy.special import gammaln, logsumexp



ROOT = Path(__file__).resolve().parent
NU = 4.0
BASELINE_LABELS = {"exponential": "Exponential", "biexponential": "Biexponential", "exp_power": "Exponential + power-law"}

def log_baseline_curve(weeks, baseline_model, parameters, reference_week=145, peak_week=16, backend=np):
    """Log baseline, normalized to exp(beta) at the same reference week.

For posterior batches pass parameters as draw x 1 arrays. The same expression
supports NumPy and PyTensor, avoiding a separate plotting approximation.
"""
    x = np.asarray(weeks, dtype=float)
    beta = parameters["log_baseline_mid"]
    if baseline_model == "exponential":
        return beta-parameters["rate"]*(x-reference_week)
    age, reference_age = x-peak_week, reference_week-peak_week
    if np.any(age < 0) or reference_age < 0:
        raise ValueError("Component ages must be nonnegative weeks since the peak")
    weight = parameters["weight"]
    log_w, log_other = backend.log(weight), backend.log1p(-weight)
    if baseline_model == "biexponential":
        slow = parameters["slow_rate"]
        fast = slow+parameters["rate_gap"]
        def shape(s):
            return backend.logaddexp(log_w-fast*s, log_other-slow*s)
    elif baseline_model == "exp_power":
        rate, exponent, scale = (parameters[k] for k in ["rate", "power_exponent", "power_scale"])
        def shape(s):
            return backend.logaddexp(log_w-rate*s, log_other-exponent*backend.log1p(s/scale))
    else:
        raise ValueError(f"Unknown baseline: {baseline_model}")
    return beta+shape(age)-shape(reference_age)
