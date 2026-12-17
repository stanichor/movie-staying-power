"""Release-year cohort data, baseline priors and result image identities."""
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import decay_model_utils as m
import numpy as np
from scipy.special import expit, logit

ROOT=m.ROOT
SOURCES=['data/decay/linked/post_peak_trajectory.csv','data/decay/linked/movie_quality.json','data/weekly/release_dates.json']


def configuration(baseline_model):
    if baseline_model=='biexponential':
        names=['log_level','log_slow_rate','log_rate_gap','logit_weight','log_sigma']
        centers=np.array([math.log(10),math.log(math.log(2)/52),math.log(math.log(2)/26),0.,math.log(.1)])
        scales=np.array([1.5,1.,1.,1.5,.5])
    elif baseline_model=='exp_power':
        names=['log_level','log_rate','log_power_exponent','log_power_scale','logit_weight','log_sigma']
        centers=np.array([math.log(10),math.log(math.log(2)/52),0.,math.log(26),0.,math.log(.1)])
        scales=np.array([1.5,1.,1.,1.,1.5,.5])
    else:raise ValueError(baseline_model)
    centered=[0,len(names)-1]
    return names,centers,scales,centered,[k for k in range(len(names)) if k not in centered]


def reported_parameters(baseline_model):
    return (['fast_half_life','slow_half_life','weight','sigma'] if baseline_model=='biexponential'
            else ['exp_half_life','power_exponent','power_scale','weight','sigma'])


def baseline_parameters(baseline_model):
    return (['slow_rate','rate_gap','weight'] if baseline_model=='biexponential'
            else ['rate','power_exponent','power_scale','weight'])

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
