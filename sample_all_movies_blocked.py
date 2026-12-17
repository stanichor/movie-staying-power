"""Exact blocked sampler for the unchanged PyMC movie hierarchy.

NUTS updates population parameters and missing innovations (49 dimensions).
Independent per-film mixture-t Metropolis steps update each movie's seven
coordinates. Both steps preserve the same full PyMC posterior.
"""
import argparse
import json
import pickle
from pathlib import Path
import time

import model_all_movies_ar1 as a
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp,gammaln

DF=7.


def load_checkpoint(folder):
    """Read a retained composite checkpoint or a legacy full-NUTS checkpoint."""
    if (folder/'initial_points.npz').exists() and not (folder/'latest_state.pkl').exists():
        with np.load(folder/'initial_points.npz') as saved:return None,{key:saved[key] for key in saved.files}
    with (folder/'latest_state.pkl').open('rb') as stream:state=pickle.load(stream)
    if isinstance(state,dict):
        point={**state['rest'].z,'movie':state['movie']}
    else:point=state.z
    return state,point


def slice_draw(logdensity,current,key,width=1.):
    """Univariate stepping-out/shrinkage slice kernel, without truncation."""
    import jax
    import jax.numpy as jnp
    key,height_key,offset_key=jax.random.split(key,3)
    height=logdensity(current)-jax.random.exponential(height_key)
    left=current-width*jax.random.uniform(offset_key);right=left+width
    def safe(x):
        value=logdensity(x)
        return jnp.where(jnp.isfinite(value),value,-jnp.inf)
    left,nleft=jax.lax.while_loop(lambda value:safe(value[0])>height,
        lambda value:(value[0]-width,value[1]+1),(left,jnp.array(0)))
    right,nright=jax.lax.while_loop(lambda value:safe(value[0])>height,
        lambda value:(value[0]+width,value[1]+1),(right,jnp.array(0)))
    def shrink(state):
        key,left,right,candidate,accepted,count=state
        key,drawkey=jax.random.split(key)
        candidate=jax.random.uniform(drawkey,minval=left,maxval=right)
        accepted=safe(candidate)>=height
        left=jnp.where((~accepted)&(candidate<current),candidate,left)
        right=jnp.where((~accepted)&(candidate>=current),candidate,right)
        return key,left,right,candidate,accepted,count+1
    key,_,_,candidate,_,count=jax.lax.while_loop(lambda value:~value[4],shrink,
        (key,left,right,current,jnp.array(False),jnp.array(0)))
    return candidate,key,count+nleft+nright


def fit_proposals(source,output):
    movies,_,_,_,_=a.load_data()
    posterior=a.m.az.from_netcdf(source/'posterior.nc').posterior
    raw=a.raw_from_posterior(posterior)
    total=raw['population'].shape[0]*raw['population'].shape[1]
    flat={key:value.reshape((total,*value.shape[2:])) for key,value in raw.items()}
    index=np.linspace(0,len(flat['population'])-1,min(len(flat['population']),2000),dtype=int)
    with np.load(source/'whitening.npz') as saved:transform={key:saved[key] for key in saved.files}
    values=np.stack([a.inverse({key:value[i] for key,value in flat.items()},transform)['movie'] for i in index])
    dimension=values.shape[-1]
    rates=np.asarray(posterior.log_rate.transpose('chain','draw','movie')).reshape(-1,len(movies))[index]
    means=[];cholesky=[]
    for film in range(len(movies)):
        x=values[:,film];center=x.mean(axis=0);cov=np.cov(x,rowvar=False)
        cov=.95*cov+.05*np.diag(np.diag(cov))+np.eye(dimension)*1e-5
        lower=np.linalg.cholesky(cov);white=solve_triangular(lower,(x-center).T,lower=True).T
        split=rates[:,film]<=np.median(rates[:,film]);responsibility=np.column_stack([split,~split]).astype(float)
        weight=np.array([.5,.5])
        for _ in range(15):
            count=responsibility.sum(axis=0)+1e-10
            mean=responsibility.T@white/count[:,None]
            covariance=[];logdensity=[]
            for k in range(2):
                difference=white-mean[k]
                matrix=np.einsum('n,ni,nj->ij',responsibility[:,k],difference,difference)/count[k]+np.eye(dimension)*.03
                covariance.append(matrix);factor=np.linalg.cholesky(matrix)
                norm=solve_triangular(factor,difference.T,lower=True).T
                logdensity.append(np.log(weight[k])-.5*np.sum(norm**2,axis=1)-np.log(np.diag(factor)).sum()-.5*dimension*np.log(2*np.pi))
            logdensity=np.column_stack(logdensity)
            responsibility=np.exp(logdensity-logsumexp(logdensity,axis=1)[:,None])
            weight=np.maximum(responsibility.mean(axis=0),.02);weight/=weight.sum()
        means.append(np.array([center+lower@v for v in mean]))
        cholesky.append(np.array([np.linalg.cholesky(lower@v@lower.T*((DF-2)/DF)+np.eye(dimension)*1e-6) for v in covariance]))
    cholesky=np.asarray(cholesky)
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/'proposals.npz',means=np.asarray(means),cholesky=cholesky,
             inverse_cholesky=np.linalg.inv(cholesky),
             logdet=np.log(np.diagonal(cholesky,axis1=-2,axis2=-1)).sum(axis=-1),
             weights=np.ones((len(movies),2))*.5)
    record={'source_posterior':str(source/'posterior.nc'),'source_posterior_sha256':a.h.digest(source/'posterior.nc'),
            'proposal':'Two balanced multivariate Student-t(7) components per film, fitted to preliminary sampler coordinates. Exact MH correction; proposal is not a prior or posterior approximation.',
            'films':movies,'training_draws':len(index),'source_code_sha256':a.h.digest(__file__)}
    (output/'proposal_provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'proposals_ready':True,'movies':len(movies)}),flush=True)


def functions(model,data,transform,proposal):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaln as jgammaln,logsumexp as jlogsumexp
    from pymc.sampling.jax import get_jaxified_logp
    density=get_jaxified_logp(model);groups=a.padded_groups(data,len(transform['likelihood_anchor']))
    families=len(a.NAMES);dimension=proposal['means'].shape[-1]
    def logp(z):
        point=a.unpack(a.forward(z,transform,jnp))
        return density([point[var.name] for var in model.value_vars])+a.transport_log_jacobian(z,transform,jnp)
    def tlog(x,scale):
        return jgammaln(2.5)-jgammaln(2.)-.5*jnp.log(4*jnp.pi)-jnp.log(scale)-2.5*jnp.log1p((x/scale)**2/4)
    def local_logp(z):
        original=a.forward(z,transform,jnp);point=a.unpack(original)
        pop=original['population'];mu=pop[:families];spread=jnp.exp(pop[families:])
        beta=point['log_level'];log_sigma=point['log_sigma'];weak=point['weak_standardized'];unit_logit=point['rho_unit_logodds__']
        score=-.5*((beta-mu[0])/spread[0])**2-jnp.log(spread[0])
        score+=-.5*((log_sigma-mu[-1])/spread[-1])**2-jnp.log(spread[-1])
        score+=-.5*jnp.sum(weak**2,axis=0)-.5*families*jnp.log(2*jnp.pi)+jnp.log(6.)
        score+=2*jax.nn.log_sigmoid(unit_logit)+2*jax.nn.log_sigmoid(-unit_logit)
        sigma=jnp.exp(log_sigma);rho=2*jax.nn.sigmoid(unit_logit)-1
        theta={a.NAMES[k]:mu[k]+spread[k]*weak[i] for i,k in enumerate(a.WEAK)}
        pars={'rate':jnp.exp(theta['log_rate']),'power_exponent':jnp.exp(theta['log_power_exponent']),
              'power_scale':jnp.exp(theta['log_power_scale']) if 'log_power_scale' in theta else jnp.ones_like(beta),
              'weight':jax.nn.sigmoid(theta['logit_weight'])}
        for group in groups:
            films=group['films'];s=sigma[films];r=rho[films]
            base=a.m.log_baseline_curve(group['age'],'exp_power',{'log_baseline_mid':beta[films,None],
                **{key:val[films,None] for key,val in pars.items()}},reference_week=129,peak_week=0,backend=jnp)
            residual=group['log_interest']-base
            if len(group['missing_subset']):
                mm=group['missing_movie_local'];rr=r[mm]
                value=rr**group['missing_distance']*residual.ravel()[group['missing_previous']]
                value+=s[mm]*jnp.sqrt(1-rr*rr)*((rr[:,None]**group['missing_powers']*group['missing_weights'])@z['missing'][group['missing_subset']])
                residual=residual.ravel().at[group['missing_positions']].set(value).reshape(group['log_interest'].shape)
            value=tlog(residual[:,0],s)
            innovation=residual[:,1:]-r[:,None]*residual[:,:-1]
            later=tlog(innovation,s[:,None]*jnp.sqrt(1-r[:,None]**2))
            value+=jnp.where(group['observed_mask'][:,1:],later,0.).sum(axis=1)
            score=score.at[films].add(value)
        return score
    normalizer=float(gammaln((DF+dimension)/2)-gammaln(DF/2)-.5*dimension*np.log(DF*np.pi))
    def logq(x):
        delta=x[:,None,:]-proposal['means']
        white=jnp.einsum('mkij,mkj->mki',proposal['inverse_cholesky'],delta)
        component=(jnp.log(proposal['weights'])+normalizer-proposal['logdet']
                   -.5*(DF+dimension)*jnp.log1p(jnp.sum(white*white,axis=-1)/DF))
        return jlogsumexp(component,axis=1)
    def metropolis(z,key):
        nextkey,choice_key,normal_key,chi_key,accept_key=jax.random.split(key,5)
        n=z['movie'].shape[0]
        component=(jax.random.uniform(choice_key,(n,))>proposal['weights'][:,0]).astype(int)
        normal=jax.random.normal(normal_key,(n,dimension))
        chi=2*jax.random.gamma(chi_key,DF/2,(n,))
        perturbation=normal*jnp.sqrt(DF/chi)[:,None]
        proposed=proposal['means'][jnp.arange(n),component]+jnp.einsum('mij,mj->mi',proposal['cholesky'][jnp.arange(n),component],perturbation)
        candidate={**z,'movie':proposed}
        old=local_logp(z);new=local_logp(candidate)
        ratio=new-old+logq(z['movie'])-logq(proposed)
        accept=jnp.isfinite(new)&(jnp.log(jax.random.uniform(accept_key,(n,)))<jnp.minimum(ratio,0.))
        updated={**z,'movie':jnp.where(accept[:,None],proposed,z['movie'])}
        return updated,nextkey,accept
    def interweave(z,key):
        import condition_all_movie_geometry as conditional
        original=a.forward(z,transform,jnp);n=len(transform['likelihood_anchor'])
        def update(state,family):
            original,key,count=state;pop=original['population'];film=original['movie']
            position=families+family;column=family+1
            old=pop[position];sumsq=jnp.exp(2*old)*jnp.sum(film[:,column]**2)
            prior_scale=jnp.asarray(a.SCALES)[family]
            def centered(x):return -(n-1)*x-.5*sumsq*jnp.exp(-2*x)-.5*jnp.exp(2*x)/(prior_scale*prior_scale)
            value,key,count1=slice_draw(centered,old,key,width=.25)
            film=film.at[:,column].multiply(jnp.exp(old-value));pop=pop.at[position].set(value)
            def noncentered(x):
                point=a.unpack({'population':pop.at[position].set(x),'movie':film,'missing':original['missing']})
                return density([point[var.name] for var in model.value_vars])
            value,key,count2=slice_draw(noncentered,value,key,width=1.)
            original={'population':pop.at[position].set(value),'movie':film,'missing':original['missing']}
            return (original,key,count+count1+count2),None
        (original,key,count),_=jax.lax.scan(update,(original,key,jnp.array(0)),jnp.asarray(a.WEAK))
        transformed=conditional.inverse(original,transform,jnp)
        if 'log_power_scale' not in a.NAMES:return transformed,key,count
        # At fixed conditional film coordinates, move the raw population
        # log-SD directly. The affine population change has constant Jacobian.
        population=original['population'];position=families+a.NAMES.index('log_power_scale')
        def candidate(x):
            return {**transformed,'population':jnp.linalg.solve(transform['population_cholesky'],
                population.at[position].set(x)-transform['population_mean'])}
        value,key,count3=slice_draw(lambda x:logp(candidate(x)),population[position],key,width=.75)
        return candidate(value),key,count+count3
    return logp,local_logp,logq,metropolis,interweave


def main():
    global a
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','check-resume','fit'])
    parser.add_argument('--source',help='Defaults to the accepted run in selected_run.json')
    parser.add_argument('--fixed-c-one',action='store_true',help='Fit the matched hierarchy with power-law scale fixed to one week')
    parser.add_argument('--attempt',default='next_fit')
    parser.add_argument('--resume-from')
    parser.add_argument('--interweave',action='store_true')
    parser.add_argument('--discard-parent',action='store_true')
    parser.add_argument('--burnin',type=int,default=0)
    parser.add_argument('--movie-steps',type=int,default=1)
    parser.add_argument('--conditional-nuts-movie',action='append',default=[])
    parser.add_argument('--conditional-tune',type=int,default=200)
    parser.add_argument('--tune',type=int,default=500)
    parser.add_argument('--draws',type=int,default=1000)
    parser.add_argument('--block',type=int,default=50)
    parser.add_argument('--seed',type=int,default=20261204)
    args=parser.parse_args()
    if args.fixed_c_one:
        import model_all_movies_fixed_c as fixed
        a=fixed
    if args.source is None:args.source=args.resume_from or json.loads((a.BASE/'selected_run.json').read_text())['attempt']
    source=a.BASE/args.source;folder=a.BASE/args.attempt
    if folder.resolve()==source.resolve():raise ValueError('Use a separate output folder to preserve the source run')
    resume=a.BASE/args.resume_from if args.resume_from else None
    if resume and folder.resolve()==resume.resolve():raise ValueError('Use a separate output folder to preserve the resumed run')
    folder.mkdir(parents=True,exist_ok=True)
    if resume:
        for name in ['proposals.npz','proposal_provenance.json','implementation_checks.json']:
            if (resume/name).exists():(folder/name).write_bytes((resume/name).read_bytes())
    if args.command=='prepare':
        if (source/'proposals.npz').exists():
            for name in ['proposals.npz','proposal_provenance.json','implementation_checks.json']:
                if (source/name).exists():(folder/name).write_bytes((source/name).read_bytes())
            print('Reused the retained fixed proposals; no preliminary fit is required',flush=True)
        else:fit_proposals(source,folder)
        return
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import NUTS
    from pymc.sampling.jax import get_jaxified_logp
    movies,info,rows,excluded,data=a.load_data();model=a.build_model(movies,data)
    with np.load(source/'whitening.npz') as saved:transform={key:saved[key] for key in saved.files}
    if resume:
        with np.load(resume/'whitening.npz') as saved:
            assert set(saved.files)==set(transform),'Resume geometry differs from source geometry'
            for key,value in transform.items():np.testing.assert_array_equal(value,saved[key])
    proposal_folder=folder if (folder/'proposals.npz').exists() else source
    with np.load(proposal_folder/'proposals.npz') as saved:proposal={key:jnp.asarray(saved[key]) for key in saved.files}
    full_logp,local_logp,logq,metropolis,interweave=functions(model,data,transform,proposal)
    _,source_point=load_checkpoint(source)
    old_z={key:jnp.asarray(val) for key,val in source_point.items()}
    if args.command=='check':
        from scipy.stats import multivariate_t
        rng=np.random.default_rng(30);z={key:val[0] for key,val in old_z.items()}
        candidate={**z,'movie':z['movie']+jnp.asarray(rng.normal(0,.03,z['movie'].shape))}
        fj=jax.jit(full_logp);fl=jax.jit(local_logp)
        np.testing.assert_allclose(float(fj(candidate)-fj(z)),float((fl(candidate)-fl(z)).sum()),rtol=1e-7,atol=1e-6)
        for title in ['Cars 2 (2011)','The Hobbit: The Battle of the Five Armies (2014)']:
            i=movies.index(title);candidate={**z,'movie':z['movie'].at[i].add(.03)}
            np.testing.assert_allclose(float(fj(candidate)-fj(z)),float(fl(candidate)[i]-fl(z)[i]),rtol=1e-7,atol=1e-6)
            candidate={**z,'movie':z['movie'].at[i].set(proposal['means'][i,1])}
            np.testing.assert_allclose(float(fj(candidate)-fj(z)),float(fl(candidate)[i]-fl(z)[i]),rtol=1e-7,atol=1e-6)
        q=np.asarray(jax.jit(logq)(z['movie']));x=np.asarray(z['movie'])
        for i in [0,movies.index('Cars 2 (2011)'),len(movies)-1]:
            expected=[]
            for k in range(2):
                lower=np.asarray(proposal['cholesky'][i,k]);cov=lower@lower.T
                expected.append(np.log(.5)+multivariate_t.logpdf(x[i],loc=np.asarray(proposal['means'][i,k]),shape=cov,df=DF))
            np.testing.assert_allclose(q[i],logsumexp(expected),rtol=1e-10,atol=1e-10)
        import condition_all_movie_geometry as conditional
        raw=a.forward(z,transform,jnp)
        reconstructed=conditional.inverse(raw,transform,jnp)
        for name in z:np.testing.assert_allclose(reconstructed[name],z[name],rtol=1e-9,atol=1e-9)
        density=get_jaxified_logp(model)
        def raw_density(value):
            point=a.unpack(value)
            return density([point[v.name] for v in model.value_vars])
        raw_density=jax.jit(raw_density)
        for family in a.WEAK:
            position=len(a.NAMES)+family;column=family+1
            old=float(raw['population'][position]);new=old+.21
            shifted={**raw,'population':raw['population'].at[position].set(new),
                     'movie':raw['movie'].at[:,column].multiply(jnp.exp(old-new))}
            ss=np.exp(2*old)*float(jnp.sum(raw['movie'][:,column]**2));n=len(movies)
            def cp(x):return -(n-1)*x-.5*ss*np.exp(-2*x)-.5*np.exp(2*x)/a.SCALES[family]**2
            np.testing.assert_allclose(cp(new)-cp(old),float(raw_density(shifted)-raw_density(raw))-n*(new-old),atol=1e-7)
            transformed=conditional.inverse(shifted,transform,jnp)
            np.testing.assert_allclose(float(fj(transformed)-a.transport_log_jacobian(transformed,transform,jnp)),float(raw_density(shifted)),atol=1e-7)
        result,_,_=jax.jit(interweave)(z,jax.random.PRNGKey(81))
        assert np.isfinite(float(fj(result)))
        (folder/'implementation_checks.json').write_text(json.dumps({'per_film_mh_differences_match_full_pymc_target':True,
            'missing_week_movie_density_verified':True,'mixture_t_proposal_density_matches_scipy':True,
            'interweaving_centered_conditional_jacobian_verified':True,'interweaving_inverse_verified':True},indent=2)+'\n')
        print('Blocked target and proposal checks passed',flush=True);return
    if (folder/'posterior.nc').exists():raise FileExistsError(folder)
    if proposal_folder!=folder:
        for name in ['proposals.npz','proposal_provenance.json','implementation_checks.json']:
            if (source/name).exists():(folder/name).write_bytes((source/name).read_bytes())
    np.savez(folder/'whitening.npz',**transform);np.savez(folder/'inputs.npz',**data)
    for path,name in [(Path(__file__),'model_source.py'),(Path(a.__file__),'hierarchy_reference_source.py'),
                      (Path(a.m.__file__),'baseline_reference_source.py')]:
        (folder/name).write_bytes(path.read_bytes())
    if args.fixed_c_one:(folder/'shared_model_source.py').write_bytes(Path(a.unrestricted.__file__).read_bytes())
    import condition_all_movie_geometry as conditional
    (folder/'transport_source.py').write_bytes(Path(conditional.__file__).read_bytes())
    base_record=json.loads(((resume or source)/'run.json').read_text())
    record={key:base_record[key] for key in ['movies','observations','missing_states','sampled_dimensions','sources','parameter_names','population_location_prior','population_scale_prior','rho_prior','missing_prior','model']}
    record.update(arguments={**vars(args),'command':'fit','chains':4,'max_treedepth':11},
        sampler=f'Blocked NUTS ({2*len(a.NAMES)+len(data["missing_indices"])} population/missing dimensions) plus exact independent per-movie mixture-t Metropolis updates',
        model_source_sha256=a.h.digest(__file__),source_posterior_sha256=(a.h.digest(source/'posterior.nc') if (source/'posterior.nc').exists() else base_record['source_posterior_sha256']),
        status='sampling',started_utc=a.dt.datetime.now(a.dt.timezone.utc).isoformat(),
        proposal_correction='Each movie accepts with its exact conditional PyMC likelihood/prior difference plus reverse/forward proposal-density ratio; population held fixed. Conditional film Jacobians cancel. No prior or likelihood approximation.',
        energy_diagnostic='BFMI uses energies of the NUTS population/missing block before movie MH updates.')
    if 'fixed_parameters' in base_record:record['fixed_parameters']=base_record['fixed_parameters']
    (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    def rest_logp(rest,movie):return full_logp({'population':rest['population'],'missing':rest['missing'],'movie':movie})
    rest_vg=jax.value_and_grad(lambda rest,movie:-rest_logp(rest,movie),argnums=0)
    def rest_model(movie):
        p_dist=dist.Normal(jnp.zeros(2*len(a.NAMES)),jnp.ones(2*len(a.NAMES))).to_event(1)
        x_dist=dist.Normal(jnp.zeros(len(data['missing_indices'])),jnp.ones(len(data['missing_indices']))).to_event(1)
        population=numpyro.sample('population',p_dist);missing=numpyro.sample('missing',x_dist)
        value=rest_logp({'population':population,'missing':missing},movie)
        numpyro.factor('pymc_target',value-p_dist.log_prob(population)-x_dist.log_prob(missing))
    kernel=NUTS(model=rest_model,dense_mass=True,step_size=.1,target_accept_prob=.95,max_tree_depth=(7,11))
    keys=jax.random.split(jax.random.PRNGKey(args.seed),4)
    def initialize(key,rest,movie):return kernel.init(key,args.tune,init_params=rest,model_args=(movie,),model_kwargs={})
    rest={'population':old_z['population'],'missing':old_z['missing']}
    dummy=initialize(keys[0],{key:val[0] for key,val in rest.items()},old_z['movie'][0])
    exact_value,exact_gradient=rest_vg({key:val[0] for key,val in rest.items()},old_z['movie'][0])
    np.testing.assert_allclose(np.asarray(dummy.potential_energy),np.asarray(exact_value),rtol=1e-10,atol=1e-7)
    for key in rest:np.testing.assert_allclose(np.asarray(dummy.z_grad[key]),np.asarray(exact_gradient[key]),rtol=1e-7,atol=1e-7)
    record['conditional_nuts_density_and_gradients_verified']=True
    initial=jax.vmap(initialize)(keys,rest,old_z['movie'])
    state={'rest':initial,'movie':old_z['movie']}
    prior_draws=0
    if resume:
        assert base_record['arguments']['tune']==args.tune
        with (resume/'latest_state.pkl').open('rb') as f:state=pickle.load(f)
        if not args.discard_parent:
            prior_draws=a.m.az.from_netcdf(resume/'posterior.nc').posterior.sizes['draw']
        record.update(resumed_from=args.resume_from,previous_draws_per_chain=prior_draws,
                      previous_posterior_sha256=a.h.digest(resume/'posterior.nc'))
    focused_indices=jnp.asarray([movies.index(name) for name in args.conditional_nuts_movie])
    if len(focused_indices):
        def focus_logp(value,context):
            return full_logp({**context,'movie':context['movie'].at[focused_indices].set(value)})
        focus_vg=jax.value_and_grad(lambda value,context:-focus_logp(value,context))
        def focus_model(context):
            auxiliary=dist.Normal(jnp.zeros((len(focused_indices),len(a.NAMES)+1)),1.).to_event(2)
            value=numpyro.sample('movie',auxiliary)
            numpyro.factor('pymc_target',focus_logp(value,context)-auxiliary.log_prob(value))
        focused_kernel=NUTS(model=focus_model,dense_mass=True,target_accept_prob=.95,
                            max_tree_depth=(7,10),step_size=.1)
        context={key:jnp.asarray(value) for key,value in {
            'population':state['rest'].z['population'],'missing':state['rest'].z['missing'],'movie':state['movie']}.items()}
        def init_focus(key,context):
            return focused_kernel.init(key,args.conditional_tune,
                init_params={'movie':context['movie'][focused_indices]},model_args=(context,),model_kwargs={})
        focus_keys=jax.vmap(lambda key:jax.random.split(key)[0])(state['rest'].rng_key)
        dummy_focus=init_focus(focus_keys[0],jax.tree.map(lambda value:value[0],context))
        expected,gradient=focus_vg(dummy_focus.z['movie'],jax.tree.map(lambda value:value[0],context))
        np.testing.assert_allclose(dummy_focus.potential_energy,expected,atol=1e-7)
        np.testing.assert_allclose(dummy_focus.z_grad['movie'],gradient,atol=1e-7)
        if 'focused' not in state:
            assert (args.burnin if resume else args.tune)>=args.conditional_tune
            state['focused']=jax.vmap(init_focus)(focus_keys,context)
        record['conditional_movie_nuts_target_verified']=True
    else:state.pop('focused',None)
    state.pop('whole',None)
    # Each transition is a Gibbs composition: a conditional NUTS step followed
    # by independent conditional Metropolis steps for all films.
    def step(composite,_):
        rest_state=composite['rest'];movie=composite['movie']
        potential,gradient=rest_vg(rest_state.z,movie)
        rest_state=rest_state._replace(potential_energy=potential,z_grad=gradient)
        updated=kernel.sample(rest_state,model_args=(movie,),model_kwargs={})
        z={'population':updated.z['population'],'missing':updated.z['missing'],'movie':movie}
        def movie_step(carry,_):
            value,key=carry
            value,key,accepted=metropolis(value,key)
            return (value,key),accepted
        (z,nextkey),accepted=jax.lax.scan(movie_step,(z,updated.rng_key),None,length=args.movie_steps)
        accepted=accepted.mean(axis=0)
        count=jnp.array(0)
        if args.interweave:z,nextkey,count=interweave(z,nextkey)
        focused_state=None
        if len(focused_indices):
            focused_state=composite['focused']
            current=z['movie'][focused_indices]
            potential,gradient=focus_vg(current,z)
            nextkey,focus_key=jax.random.split(nextkey)
            focused_state=focused_state._replace(z={'movie':current},potential_energy=potential,
                                                z_grad={'movie':gradient},rng_key=focus_key)
            focused_state=focused_kernel.sample(focused_state,model_args=(z,),model_kwargs={})
            z={**z,'movie':z['movie'].at[focused_indices].set(focused_state.z['movie'])}
        lp=full_logp(z)
        updated=updated._replace(rng_key=nextkey,z={'population':z['population'],'missing':z['missing']},potential_energy=-lp)
        stats={'potential_energy':-lp,'energy':updated.energy,'num_steps':updated.num_steps,
               'accept_prob':updated.accept_prob,'diverging':updated.diverging,'mh_accepted':accepted,'slice_evaluations':count}
        composite={'rest':updated,'movie':z['movie']}
        if focused_state is not None:
            composite['focused']=focused_state
            stats['diverging']=stats['diverging']|focused_state.diverging
            stats['num_steps']=jnp.maximum(stats['num_steps'],focused_state.num_steps)
            stats['focused_num_steps']=focused_state.num_steps
            stats['focused_diverging']=focused_state.diverging
        return composite,(z,stats)
    if args.command=='check-resume':
        assert resume is not None,'Specify a retained --resume-from run'
        before=np.asarray(state['rest'].i)
        checked,(point,statistics)=jax.pmap(lambda value:step(value,None))(state)
        np.testing.assert_array_equal(np.asarray(checked['rest'].i),before+1)
        for value in jax.tree.leaves(point):assert np.isfinite(np.asarray(value)).all()
        assert np.isfinite(np.asarray(statistics['potential_energy'])).all()
        result={'resumed_one_step_per_chain':True,'chains':4,'posterior_written':False,
                'source':args.source,'resume_from':args.resume_from,
                'divergences':int(np.asarray(statistics['diverging']).sum())}
        (folder/'resume_check.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True);return
    def advance(chain_state):return jax.lax.scan(step,chain_state,None,length=args.block)
    execute=jax.pmap(advance)
    began=time.monotonic();chunks=[];stat_chunks=[]
    assert args.tune%args.block==0 and args.draws%args.block==0 and args.burnin%args.block==0
    stages=([('burnin',args.burnin)] if args.burnin else [])+[('sampling',args.draws)] if resume else [('warmup',args.tune),('sampling',args.draws)]
    for stage,iterations in stages:
        for index in range(iterations//args.block):
            state,(z,statistics)=execute(state)
            z={key:np.asarray(value) for key,value in z.items()}
            statistics={key:np.asarray(value) for key,value in statistics.items()}
            if stage=='sampling':
                np.savez_compressed(folder/f'sample_block_{index:03d}.npz',**z,**{f'stats_{key}':value for key,value in statistics.items()})
                chunks.append(z);stat_chunks.append(statistics)
            with (folder/'latest_state.pkl').open('wb') as f:pickle.dump(jax.device_get(state),f)
            record.update(stage=stage,completed_in_stage=(index+1)*args.block,elapsed_sampling_seconds=time.monotonic()-began)
            if stage=='sampling':record['draws_completed_per_chain']=(index+1)*args.block
            (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
            print(json.dumps({'stage':stage,'completed':record['completed_in_stage'],'elapsed_seconds':time.monotonic()-began,
                'mean_steps':float(statistics['num_steps'].mean()),'mh_acceptance':float(statistics['mh_accepted'].mean()),
                'divergences':int(statistics['diverging'].sum())}),flush=True)
    z={key:np.concatenate([c[key] for c in chunks],axis=1) for key in chunks[0]}
    extra={key:np.concatenate([c[key] for c in stat_chunks],axis=1) for key in stat_chunks[0]}
    raw=a.raw_from_samples(z,transform)
    statistics={'diverging':extra['diverging'],'energy':extra['energy'],'lp':-extra['potential_energy'],
        'n_steps':extra['num_steps'],'tree_depth':np.ceil(np.log2(extra['num_steps']+1)).astype(int),
        'acceptance_rate':extra['accept_prob']}
    idata=a.posterior_from_raw(raw,movies,data,statistics)
    if resume and not args.discard_parent:
        idata=a.append_posterior(a.m.az.from_netcdf(resume/'posterior.nc'),idata)
        record['total_draws_per_chain']=idata.posterior.sizes['draw']
    idata.to_netcdf(folder/'posterior.nc')
    record.update(status='sampled',elapsed_seconds=time.monotonic()-began,
        cumulative_elapsed_seconds=base_record.get('cumulative_elapsed_seconds',base_record['elapsed_seconds'])+time.monotonic()-began,
        posterior_sha256=a.h.digest(folder/'posterior.nc'))
    record['diagnostics']=a.diagnostics(idata,11)
    if len(focused_indices):
        focused_hits=int((extra['focused_num_steps']>=1023).sum())
        if resume and not args.discard_parent:focused_hits+=base_record['diagnostics'].get('focused_depth_limit_hits',0)
        record['diagnostics']['focused_depth_limit_hits']=focused_hits
        record['diagnostics']['passes_basic_checks'] &= focused_hits==0
    (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    names=a.NAMES+['population_location','population_scale','rho','sigma','weight','rate','power_exponent','exp_half_life']
    if 'log_power_scale' in a.NAMES:names+=['power_scale']
    a.m.az.summary(idata,var_names=names,hdi_prob=.9).to_csv(folder/'parameter_summary.csv')
    with (folder/'metropolis_acceptance.csv').open('w') as f:
        f.write('movie,acceptance_fraction\n')
        import csv
        writer=csv.writer(f)
        rates=extra['mh_accepted'].mean(axis=(0,1))
        if resume and not args.discard_parent:
            previous_rates={row['movie']:float(row['acceptance_fraction']) for row in csv.DictReader((resume/'metropolis_acceptance.csv').open())}
            rates=np.array([(previous_rates[movie]*prior_draws+value*args.draws)/(prior_draws+args.draws) for movie,value in zip(movies,rates)])
        for movie,value in zip(movies,rates):writer.writerow([movie,float(value)])
    a.compact_completed_draws(folder,idata.posterior.sizes['draw'])
    print(json.dumps({'diagnostics':record['diagnostics'],'elapsed_seconds':record['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
