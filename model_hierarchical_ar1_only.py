"""Hierarchical curved baseline plus Student-t AR(1), without resurgence states."""
import argparse
import datetime as dt
import csv
import json
import math
import os
from pathlib import Path
import time

import movie_cohort as h
import numpy as np
from scipy.special import logit
from scipy.optimize import least_squares


ROOT=h.ROOT
FULL_NAMES,FULL_CENTERS,FULL_SCALES,_,_=h.configuration('biexponential')
SELECT=list(range(len(FULL_NAMES)))
NAMES=[FULL_NAMES[k] for k in SELECT]
CENTERS=FULL_CENTERS[SELECT]
SCALES=FULL_SCALES[SELECT]
CENTERED=[0,4]
WEAK=[1,2,3]
REPORTED=['fast_half_life','slow_half_life','weight','sigma','rho']


def configuration(baseline_model):
    names,centers,scales,centered,weak=h.configuration(baseline_model)
    return names,centers,scales,centered,weak,h.reported_parameters(baseline_model)+['rho']
