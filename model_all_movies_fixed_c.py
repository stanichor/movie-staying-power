"""Matched 206-movie hierarchy with power-law scale fixed to one week.

Only log_power_scale and its population distribution are removed. All other
priors, observations, normalization, AR(1) errors and missing weeks are shared
with the accepted free-c model. Gaussian conditioning below chooses sampler
coordinates and proposals only; the full PyMC target is always evaluated.
"""
import json
from pathlib import Path
import time

import model_all_movies_ar1 as unrestricted
import condition_all_movie_geometry as coordinates
import numpy as np
from scipy.special import expit

h=unrestricted.h;m=unrestricted.m;ROOT=unrestricted.ROOT;dt=unrestricted.dt
BASE=ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1'
EXCLUDED=unrestricted.EXCLUDED
KEEP=[0,1,2,4,5]
NAMES=[unrestricted.NAMES[i] for i in KEEP]
CENTERS=unrestricted.CENTERS[KEEP];SCALES=unrestricted.SCALES[KEEP]
CENTERED=[0,4];WEAK=[1,2,3]
REPORTED=NAMES+['rho','sigma','weight','rate','power_exponent','exp_half_life']
load_data=unrestricted.load_data
padded_groups=unrestricted.padded_groups
forward=unrestricted.forward;inverse=unrestricted.inverse
transport_log_jacobian=unrestricted.transport_log_jacobian
raw_from_samples=unrestricted.raw_from_samples
append_posterior=unrestricted.append_posterior
compact_completed_draws=unrestricted.compact_completed_draws


def build_model(movies,data,layout='grouped'):
    return unrestricted.build_model(movies,data,layout,fixed_power_scale=1.)


def unpack(packed):
    pop=packed['population'];film=packed['movie']
    return {'population_location':pop[:5],'population_scale_log__':pop[5:],
            'log_level':film[:,0],'log_sigma':film[:,1],
            'weak_standardized':film[:,2:5].T,'rho_unit_logodds__':film[:,5],
            'missing_innovations':packed['missing']}


def raw_from_posterior(posterior):
    return unrestricted.raw_from_posterior(posterior,NAMES,WEAK)


def posterior_from_raw(raw,movies,data,stats):
    pop=raw['population'];film=raw['movie'];mu=pop[...,:5];spread=np.exp(pop[...,5:])
    weak=np.moveaxis(film[...,2:5],-1,-2)
    theta={name:(film[...,0] if k==0 else film[...,1]) if k in CENTERED else
           mu[...,k,None]+spread[...,k,None]*weak[...,WEAK.index(k),:] for k,name in enumerate(NAMES)}
    posterior={**theta,'population_location':mu,'population_scale':spread,'weak_standardized':weak,
               'rho_unit':expit(film[...,5]),'rho':2*expit(film[...,5])-1,
               'sigma':np.exp(theta['log_sigma']),'weight':expit(theta['logit_weight']),
               'missing_innovations':raw['missing'],'power_scale':np.ones_like(film[...,0])}
    for name in ['rate','power_exponent']:posterior[name]=np.exp(theta['log_'+name])
    posterior['exp_half_life']=np.log(2)/posterior['rate']
    dims={k:['movie'] for k in posterior if k not in ['population_location','population_scale','weak_standardized','missing_innovations']}
    dims.update(population_location=['parameter'],population_scale=['parameter'],weak_standardized=['weak_parameter','movie'],missing_innovations=['missing_week'])
    return m.az.from_dict(posterior=posterior,sample_stats=stats,coords={'movie':movies,'parameter':NAMES,
        'weak_parameter':[NAMES[k] for k in WEAK],'missing_week':np.arange(len(data['missing_indices']))},dims=dims)


def diagnostics(idata,limit):
    return unrestricted.diagnostics(idata,limit,parameter_names=NAMES)
