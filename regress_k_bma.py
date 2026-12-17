"""Robust Bayesian model averaging of k over lambda, log2 peak and year.

Enumerate all eight models. Marginal likelihoods integrate the fully normalized
Student-t(4) likelihood and proper priors, using independently scrambled Sobol
importance samples from multivariate-t proposals. Laplace geometry supplies
only proposals, not the reported marginal likelihoods or posterior summaries.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.integrate import dblquad
from scipy.optimize import minimize
from scipy.special import gammaln,logsumexp,ndtri
from scipy.stats import chi2,multivariate_t,norm,qmc,t

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1'
OUT=ROOT/'refits/k_bma'
PREDICTORS=['lambda','log2_peak','year']
SCALES=[.1,.25,.5]
NU=4.;SIGMA_PRIOR=.25


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Regression:
    def __init__(self,y,x):
        self.y=np.asarray(y);self.x=np.column_stack([np.ones(len(y)),x]);self.p=self.x.shape[1]

    def logtarget(self,theta,scale=.25):
        theta=np.atleast_2d(theta);beta=theta[:,:-1];ls=theta[:,-1]
        sd=np.r_[1.,np.full(self.p-1,scale)]
        residual=self.y[None,:]-beta@self.x.T
        with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
            loglike=(gammaln(2.5)-gammaln(2)-.5*np.log(4*np.pi)-ls[:,None]-
                     2.5*np.log1p(residual**2*np.exp(-2*ls[:,None])/4)).sum(axis=1)
            prior=norm.logpdf(beta,0,sd).sum(axis=1)
            prior+=.5*np.log(2/np.pi)-np.log(SIGMA_PRIOR)-.5*np.exp(2*ls)/SIGMA_PRIOR**2+ls
        return loglike+prior

    def derivatives(self,theta,scale=.25):
        beta=theta[:-1];ls=theta[-1];sigma2=np.exp(2*ls)
        sd=np.r_[1.,np.full(self.p-1,scale)]
        residual=self.y-self.x@beta;den=4*sigma2+residual**2
        gradient=np.r_[self.x.T@(5*residual/den)-beta/sd**2,
                       -len(residual)+5*np.sum(residual**2/den)-sigma2/SIGMA_PRIOR**2+1]
        hessian=np.empty((self.p+1,self.p+1))
        curvature=-5*(4*sigma2-residual**2)/den**2
        hessian[:-1,:-1]=self.x.T@(curvature[:,None]*self.x)-np.diag(1/sd**2)
        cross=self.x.T@(-40*sigma2*residual/den**2)
        hessian[:-1,-1]=cross;hessian[-1,:-1]=cross
        hessian[-1,-1]=-40*sigma2*np.sum(residual**2/den**2)-2*sigma2/SIGMA_PRIOR**2
        return gradient,hessian

    def geometry(self):
        initial=np.linalg.lstsq(self.x,self.y,rcond=None)[0]
        residual=self.y-self.x@initial
        guesses=[np.r_[initial,np.log(max(.02,np.std(residual)*.8))],
                 np.r_[np.median(self.y),np.zeros(self.p-1),np.log(.15)]]
        fits=[]
        for guess in guesses:
            fit=minimize(lambda z:-float(self.logtarget(z)[0]),guess,
                         jac=lambda z:-self.derivatives(z)[0],method='BFGS',
                         options={'gtol':1e-8,'maxiter':400})
            assert np.max(np.abs(self.derivatives(fit.x)[0]))<2e-4,(fit.message,fit.jac)
            fits.append(fit)
        assert abs(fits[0].fun-fits[1].fun)<1e-6
        mode=fits[0].x;precision=-self.derivatives(mode)[1]
        assert np.linalg.eigvalsh(precision).min()>0
        covariance=np.linalg.inv(precision)
        return mode,covariance


def weighted_quantiles(values,weights):
    order=np.argsort(values,kind='stable');v=np.asarray(values)[order];w=np.asarray(weights)[order]
    cdf=np.cumsum(w)/w.sum()
    return np.interp([.05,.5,.95],cdf,v).tolist()


def integrate_model(y,x,mask,power,replicates):
    selected=np.flatnonzero(mask);model=Regression(y,x[:,selected]);mode,covariance=model.geometry()
    dimension=len(mode);shape=covariance*1.1**2;chol=np.linalg.cholesky(shape)
    all_points=[];all_logweights=[];replicate_logs=[]
    for replicate in range(replicates):
        seed=20261203+1000*sum((j+1)*v for j,v in enumerate(mask))+replicate
        uniforms=qmc.Sobol(d=dimension+1,scramble=True,seed=seed).random_base2(power)
        uniforms=np.clip(uniforms,np.finfo(float).eps,1-np.finfo(float).eps)
        points=mode+(ndtri(uniforms[:,:dimension])@chol.T)*np.sqrt(8/chi2.ppf(uniforms[:,-1],8))[:,None]
        proposal=multivariate_t.logpdf(points,loc=mode,shape=shape,df=8)
        logweights=np.stack([model.logtarget(points,scale)-proposal for scale in SCALES])
        assert np.isfinite(logweights).all()
        replicate_logs.append(logsumexp(logweights,axis=1)-np.log(len(points)))
        all_points.append(points);all_logweights.append(logweights)
    points=np.concatenate(all_points);logweights=np.concatenate(all_logweights,axis=1)
    logz=logsumexp(logweights,axis=1)-np.log(len(points))
    posterior_weights=np.exp(logweights[1]-logsumexp(logweights[1]))
    ess=float(1/np.sum(posterior_weights**2));assert ess>len(points)*.1
    replicates_z=np.exp(np.asarray(replicate_logs)-logz[None,:])
    logz_se=replicates_z.std(axis=0,ddof=1)/np.sqrt(replicates)
    assert logz_se.max()<.005,logz_se
    full=np.zeros((len(points),x.shape[1]));full[:,selected]=points[:,1:-1]
    validation={'posterior_importance_ess':ess,'importance_points':len(points),
                'log_evidence_standard_error_by_prior_scale':logz_se.tolist(),
                'maximum_normalized_importance_weight':float(posterior_weights.max()),
                'mode_gradient_max':float(np.abs(model.derivatives(mode)[0]).max())}
    return {'mask':np.array(mask,dtype=bool),'model':model,'mode':mode,'covariance':covariance,
            'logz':logz,'replicate_logs':np.asarray(replicate_logs),
            'points':points,'beta':full,'weights':posterior_weights,'validation':validation}


def inclusion_summary(results,scale_index,prior_inclusion):
    prior=np.array([np.sum(r['mask'])*np.log(prior_inclusion)+
                    (len(r['mask'])-np.sum(r['mask']))*np.log1p(-prior_inclusion) for r in results])
    logp=np.array([r['logz'][scale_index] for r in results])+prior
    weights=np.exp(logp-logsumexp(logp))
    inclusion=sum(w*r['mask'] for w,r in zip(weights,results))
    return weights,inclusion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--power',type=int,default=14)
    parser.add_argument('--replicates',type=int,default=8)
    args=parser.parse_args();started=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    selected=json.loads((BASE/'selected_run.json').read_text());folder=BASE/selected['attempt']
    first_stage=json.loads((folder/'run.json').read_text())
    assert first_stage['diagnostics']['passes_basic_checks']
    assert selected['posterior_sha256']==first_stage['posterior_sha256']
    yearly_metadata=json.loads((folder/'variables_by_year.json').read_text())
    assert yearly_metadata['posterior_sha256']==selected['posterior_sha256']
    source=folder/'variables_by_year.csv';rows=list(csv.DictReader(source.open()))
    assert len(rows)==len({r['movie'] for r in rows})==206
    summary=json.loads((folder/'summary.json').read_text());by_name={r['movie']:r for r in summary['movies']}
    years=np.array([float(r['us_wide_release_year']) for r in rows])
    peaks=np.array([float(r['linked_weekly_peak_frozen_100']) for r in rows])
    log_peaks=np.array([float(r['log2_peak_relative_to_lowest']) for r in rows])
    y=np.array([float(r['k_posterior_median']) for r in rows])
    raw=np.column_stack([[float(r['lambda_per_week_posterior_median']) for r in rows],log_peaks,years])
    rate_rows={r['movie']:float(r['exponential_rate_lambda_per_week_posterior_median'])
               for r in csv.DictReader((folder/'parameter_histograms.csv').open())}
    np.testing.assert_array_equal(raw[:,0],[rate_rows[r['movie']] for r in rows])
    np.testing.assert_allclose(log_peaks,np.log2(peaks/peaks.min()),atol=1e-12)
    np.testing.assert_array_equal(peaks,[by_name[r['movie']]['normalization_linked_peak'] for r in rows])
    np.testing.assert_allclose(y,[by_name[r['movie']]['parameters']['power_exponent']['median'] for r in rows],rtol=1e-12)
    centers=raw.mean(axis=0);sd=raw.std(axis=0,ddof=1);x=(raw-centers)/sd
    assert np.isfinite(x).all() and np.isfinite(y).all()
    results=[]
    for mask in itertools.product([False,True],repeat=3):
        result=integrate_model(y,x,mask,args.power,args.replicates);results.append(result)
        print(json.dumps({'predictors':[n for n,v in zip(PREDICTORS,mask) if v],
             'log_evidence':float(result['logz'][1]),**result['validation']}),flush=True)
    weights,pip=inclusion_summary(results,1,.5)
    assert len(weights)==8 and abs(weights.sum()-1)<1e-12
    # Independent adaptive quadrature checks evidence normalization in the null model.
    null=results[0];model=null['model'];mode=null['mode'];chol=np.linalg.cholesky(null['covariance'])
    anchor=float(model.logtarget(mode)[0]);jac=float(np.log(np.diag(chol)).sum())
    def integrand(a,b):return float(np.exp(model.logtarget(mode+chol@np.array([a,b]))[0]-anchor+jac))
    integral,error=dblquad(integrand,-12,12,lambda _: -12,lambda _:12,epsabs=1e-9,epsrel=1e-8)
    quadrature_logz=anchor+np.log(integral)
    assert abs(quadrature_logz-null['logz'][1])<.005,(quadrature_logz,null['logz'])
    print(json.dumps({'independent_null_quadrature_log_evidence':quadrature_logz,
                      'importance_difference':float(null['logz'][1]-quadrature_logz)}),flush=True)
    coefficient_rows=[];combined_weights=np.concatenate([w*r['weights'] for w,r in zip(weights,results)])
    combined_betas=np.concatenate([r['beta'] for r in results])
    intercepts=np.concatenate([r['points'][:,0] for r in results])
    mean_intercept=float(np.sum(combined_weights*intercepts))
    mean_standardized_beta=np.sum(combined_weights[:,None]*combined_betas,axis=0)
    fitted=mean_intercept+x@mean_standardized_beta
    for j,name in enumerate(PREDICTORS):
        standardized=combined_betas[:,j];original=standardized/sd[j]
        quantiles=weighted_quantiles(original,combined_weights)
        inc_values=[];inc_weights=[]
        for w,r in zip(weights,results):
            if r['mask'][j]:inc_values.append(r['beta'][:,j]/sd[j]);inc_weights.append(w*r['weights'])
        inc_values=np.concatenate(inc_values);inc_weights=np.concatenate(inc_weights)
        conditional=weighted_quantiles(inc_values,inc_weights)
        conditional_mean=float(np.sum(inc_values*inc_weights)/inc_weights.sum())
        np.testing.assert_allclose(conditional_mean*pip[j],np.sum(combined_weights*original),rtol=1e-12,atol=1e-14)
        coefficient_rows.append({'predictor':name,'inclusion_probability':float(pip[j]),
          'model_averaged_mean':float(np.sum(combined_weights*original)),
          'lower_90':quantiles[0],'median':quantiles[1],'upper_90':quantiles[2],
          'conditional_on_inclusion_median':conditional[1],
          'conditional_on_inclusion_mean':conditional_mean,
          'conditional_on_inclusion_lower_90':conditional[0],'conditional_on_inclusion_upper_90':conditional[2],
          'standardized_mean':float(np.sum(combined_weights*standardized)),
          'standardized_lower_90':weighted_quantiles(standardized,combined_weights)[0],
          'standardized_upper_90':weighted_quantiles(standardized,combined_weights)[2],
          'probability_positive':float(np.sum(combined_weights[original>0])),
          'probability_negative':float(np.sum(combined_weights[original<0])),
          'probability_zero':float(1-pip[j])})
    model_rows=[]
    for w,r in zip(weights,results):
        model_rows.append({'predictors':' + '.join(n for n,v in zip(PREDICTORS,r['mask']) if v) or 'Intercept only',
            'posterior_model_probability':float(w),'log_marginal_likelihood':float(r['logz'][1]),
            'prior_model_probability':.125,**r['validation']})
    model_rows.sort(key=lambda r:r['posterior_model_probability'],reverse=True)
    sensitivity=[]
    for si,scale in enumerate(SCALES):
        for probability in [.25,.5,.75]:
            _,inclusion=inclusion_summary(results,si,probability)
            sensitivity.append({'coefficient_prior_sd_per_predictor_sd':scale,'prior_inclusion_probability':probability,
                                **{name+'_inclusion':float(inclusion[j]) for j,name in enumerate(PREDICTORS)}})
    # Scramble-to-scramble model-probability stability is assessed independently.
    replicate_weights=[]
    for rep in range(args.replicates):
        evidence=np.array([r['replicate_logs'][rep,1] for r in results]);replicate_weights.append(np.exp(evidence-logsumexp(evidence)))
    maximum_weight_se=float(np.asarray(replicate_weights).std(axis=0,ddof=1).max()/np.sqrt(args.replicates))
    assert maximum_weight_se<.005
    for filename,contents in [('coefficients.csv',coefficient_rows),('models.csv',model_rows),('prior_sensitivity.csv',sensitivity)]:
        with (OUT/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(contents[0]));writer.writeheader();writer.writerows(contents)
    with (OUT/'fitted_values.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['movie','k_posterior_median','bma_fitted_k_location','residual'])
        writer.writerows(zip([r['movie'] for r in rows],y,fitted,y-fitted))
    result={'outcome':'k posterior medians from the selected fixed-c=1 fit','movies':len(rows),
       'source':str(source.relative_to(ROOT)),'source_sha256':digest(source),'first_stage_posterior_sha256':selected['posterior_sha256'],
       'predictor_centers':dict(zip(PREDICTORS,centers.tolist())),'predictor_standard_deviations':dict(zip(PREDICTORS,sd.tolist())),
       'predictor_correlation_matrix':np.corrcoef(raw,rowvar=False).tolist(),
       'likelihood':'Independent Student-t residuals, nu fixed to 4; all eight additive linear predictor subsets include an intercept.',
       'priors':{'intercept':'Normal(0,1) on original k scale, at mean predictor values',
                 'included_coefficients':'Normal(0,0.25) per one sample SD increase in each predictor',
                 'sigma':'HalfNormal(0.25), Student-t scale on k scale','models':'Equal probability 1/8; independent inclusion prior 1/2'},
       'models':model_rows,'coefficients':coefficient_rows,'prior_sensitivity':sensitivity,
       'model_averaged_intercept_at_mean_predictors':mean_intercept,
       'in_sample_r_squared_of_averaged_location':float(1-np.sum((y-fitted)**2)/np.sum((y-y.mean())**2)),
       'validation':{'all_eight_models_enumerated':True,'weights_sum':float(weights.sum()),
          'independent_null_quadrature_log_evidence':quadrature_logz,
          'null_quadrature_minus_importance_log_evidence':float(quadrature_logz-null['logz'][1]),
          'maximum_model_probability_numerical_standard_error':maximum_weight_se,
          'scrambles_per_model':args.replicates,'points_per_scramble':2**args.power},
       'interpretation':'Model-averaged coefficient distributions include an exact zero when that predictor is absent; 90% intervals are equal-tailed credible intervals. Inclusion probabilities are conditional on these priors, likelihood and eight-model space. Analysis conditions on the estimated k and lambda medians and linked peaks; their first-stage uncertainty and same-year dependence are not propagated. Associations are descriptive for the selected films.',
       'elapsed_seconds':time.monotonic()-started}
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'coefficients':coefficient_rows,'models':model_rows,'elapsed_seconds':result['elapsed_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
