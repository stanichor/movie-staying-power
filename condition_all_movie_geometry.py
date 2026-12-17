"""Likelihood-informed conditional coordinates; exact Jacobian, unchanged model.

A fixed Gaussian surrogate supplies only a parameter transformation. NUTS
continues to evaluate the full PyMC Student-t AR(1) posterior.
"""
import json
import time

import model_all_movies_ar1 as a
import numpy as np
from scipy.optimize import minimize

RHO_VARIANCE=1.289868133696453


def conditional(pop,transform,backend=np):
    n=transform['population_mean'].shape[0]//2
    mu=backend.concatenate([pop[:n],backend.zeros(1)])
    tau=backend.concatenate([backend.exp(pop[n:]),backend.asarray([np.sqrt(RHO_VARIANCE)])])
    prior_precision=1/(tau*tau)
    precision=transform['likelihood_precision']+backend.eye(n+1)[None]*prior_precision[None,:,None]
    lower=backend.linalg.cholesky(precision)
    anchor=transform['likelihood_anchor']
    rhs=prior_precision*(mu-anchor)
    mean=anchor+backend.linalg.solve(precision,rhs[...,None])[...,0]
    return mean,lower


def forward(z,transform,backend=np):
    n=transform['population_mean'].shape[0]//2
    pop=transform['population_mean']+backend.matmul(transform['population_cholesky'],z['population'])
    mean,lower=conditional(pop,transform,backend)
    native=mean+backend.linalg.solve(backend.swapaxes(lower,-1,-2),z['movie'][...,None])[...,0]
    mu=pop[:n];tau=backend.exp(pop[n:])
    film=backend.concatenate([native[:,0:1],native[:,n-1:n],(native[:,1:n-1]-mu[1:n-1])/tau[1:n-1],native[:,n:n+1]],axis=1)
    return {'population':pop,'movie':film,'missing':z['missing']}


def inverse(packed,transform,backend=np):
    n=transform['population_mean'].shape[0]//2
    pop=packed['population'];film=packed['movie'];mu=pop[:n];tau=backend.exp(pop[n:])
    native=backend.column_stack([film[:,0],mu[1:n-1]+tau[1:n-1]*film[:,2:n],film[:,1],film[:,n]])
    mean,lower=conditional(pop,transform,backend)
    return {'population':backend.linalg.solve(transform['population_cholesky'],pop-transform['population_mean']),
            'movie':backend.einsum('mji,mj->mi',lower,native-mean),'missing':packed['missing']}


def log_jacobian(z,transform,backend=np):
    n=transform['population_mean'].shape[0]//2
    pop=transform['population_mean']+backend.matmul(transform['population_cholesky'],z['population'])
    _,lower=conditional(pop,transform,backend)
    return (backend.log(backend.diagonal(transform['population_cholesky'])).sum()
            -backend.log(backend.diagonal(lower,axis1=-2,axis2=-1)).sum()
            -len(transform['likelihood_anchor'])*pop[n+1:2*n-1].sum())


def raw_from_samples(z,transform):
    import jax
    import jax.numpy as jnp
    vector=jax.jit(jax.vmap(jax.vmap(lambda point:forward(point,transform,jnp))))
    parts=[];draws=z['population'].shape[1]
    for start in range(0,draws,100):
        batch={k:jnp.asarray(v[:,start:start+100]) for k,v in z.items()}
        parts.append({k:np.asarray(v) for k,v in vector(batch).items()})
    return {key:np.concatenate([p[key] for p in parts],axis=1) for key in parts[0]}
