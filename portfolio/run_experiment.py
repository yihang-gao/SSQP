"""Run one portfolio model with one optimizer; print and save its four metrics."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse, contextlib, csv, hashlib, json, multiprocessing, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from experiment import load_market, load_rf, make_model
from utils.setup_parameters import Variables
from optimizers.ssqp import solve_relax_stoch_SQP
from optimizers.linear_constraints import assert_feasible
from optimizers.m_estimator import solve_m_estimator
from optimizers.projection import project_portfolio
from portfolio_evaluation import portfolio_returns, portfolio_metrics

TOTAL=100000

def sample_indices(seed, window):
    rng=np.random.RandomState(seed)
    for _ in range(window): rng.randint(0,300,size=TOTAL)
    return rng.randint(0,300,size=TOTAL).astype(np.int32)

def check_weights(x, h):
    violation=max(abs(float(x.sum())-1.),float(np.abs(x).sum())-h.c,0.)
    if not np.isfinite(x).all() or violation>h.feasibility_tol:
        raise ValueError('Invalid investment weights')
    margin=float(np.min(h.log_shift+h.data@x)) if h.prob_type=='LOG' else None
    if margin is not None and (not np.isfinite(margin) or margin<=0):
        raise ValueError('Nonpositive LOG training margin')
    return violation,margin

def averaged_psgd(h, samples):
    x=np.full(h.dim_n,1./h.dim_n);avg=np.zeros(h.dim_n)
    maximum=0.;minimum=float('inf')
    for j,index in enumerate(samples):
        r=h.data[index]
        if h.prob_type in ('GMV','MV'):
            centered=r-h.data_mean
            gradient=centered*np.dot(centered,x)
            if h.prob_type=='MV':gradient=gradient-r
        elif h.prob_type=='EXP':
            gradient=-.1*np.exp(-.1*np.dot(x,r))*r
        else:
            margin=h.log_shift+r@x
            if margin<=0:raise ValueError('Nonpositive sampled LOG margin')
            gradient=-r/margin
        alpha=.01 if j<h.buffer_size else min(.01,(1+j-h.buffer_size)**(-h.decay_var))
        x=project_portfolio(x-alpha*gradient,h.c)
        violation,margin=check_weights(x,h)
        maximum=max(maximum,violation)
        if margin is not None:minimum=min(minimum,margin)
        avg+=(x-avg)/(j+1)
    check_weights(avg,h)
    return avg,x,dict(max_constraint_violation=maximum,min_training_margin=minimum if h.prob_type=='LOG' else None)

def fit(task):
    model,method,seed,window,output=task
    output=Path(output);data,bounds,_=load_market()
    train=data[bounds[window]-300:bounds[window],1:]
    h=make_model(model,train)
    row=dict(model=model,method=method,seed=seed,window=window,month=int(data[bounds[window],0])//100)
    started=time.perf_counter()
    if method=='M-est':
        h.random=False
        result=solve_m_estimator(h,10000,1e-7)
        x=result['x']
        np.savez(output/'states'/('%02d.npz'%window),**{k:result[k] for k in ('x','t','y','dual_eq','dual_ineq')})
        row.update(iterations=result['iterations'],kkt_residuals=result['kkt_residuals'])
    else:
        samples=sample_indices(seed,window)
        row.update(iterations=TOTAL,sampling_sha256=hashlib.sha256(samples.tobytes()).hexdigest())
        if method=='PSGD':
            x,last,diagnostics=averaged_psgd(h,samples)
            np.savez(output/'states'/('%02d.npz'%window),x_avg=x,x_last=last)
            row.update(diagnostics)
        else:
            v=Variables(h);count=0;minimum=float('inf')
            original_draw=np.random.randint
            globals_=solve_relax_stoch_SQP.__globals__;original_update=globals_['update_vars']
            def draw(low,high=None,size=None,**kwargs):
                nonlocal count
                if low!=0 or high!=300 or size!=(1,) or kwargs or count>=TOTAL:
                    raise RuntimeError('Unexpected sampling call')
                result=samples[count:count+1].copy();count+=1
                return result
            def checked_update(direction,eq,ine,alpha,state,hyper):
                nonlocal minimum
                err=original_update(direction,eq,ine,alpha,state,hyper)
                margin=float(np.min(hyper.log_shift+train@state.x))
                if not np.isfinite(margin) or margin<=0:raise ValueError('Nonpositive LOG training margin')
                minimum=min(minimum,margin)
                return err
            with (output/'logs'/('%02d.log'%window)).open('w') as log,contextlib.redirect_stdout(log):
                np.random.randint=draw
                if model=='LOG':globals_['update_vars']=checked_update
                try:
                    for chunk in range(10):
                        if solve_relax_stoch_SQP(v,h):raise RuntimeError('SSQP failed')
                        if v.iter!=count or count!=(chunk+1)*10000:raise RuntimeError('Sampling/update count mismatch')
                finally:
                    np.random.randint=original_draw;globals_['update_vars']=original_update
            assert_feasible(v,h);x=v.x
            np.save(output/'states'/('%02d.npy'%window),v)
            row.update(min_training_margin=minimum if model=='LOG' else None,
                hessian_mode_counts=v.hessian_mode_counts,
                hessian_reason_counts=v.hessian_reason_counts,
                hessian_lambda_min_seen=v.hessian_lambda_min_seen,
                hessian_lambda_max_seen=v.hessian_lambda_max_seen,
                last_hessian_info=v.last_hessian_info)
    violation,margin=check_weights(x,h)
    row.update(final_constraint_violation=violation,final_training_margin=margin,runtime_sec=time.perf_counter()-started)
    np.save(output/'weights'/('%02d.npy'%window),x)
    (output/'audits'/('%02d.json'%window)).write_text(json.dumps(row,indent=2))
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('GMV','MV','EXP','LOG'),required=True)
    parser.add_argument('--method',choices=('SSQP','PSGD','M-est'),required=True)
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--workers',type=int,default=15)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 0<=args.seed<2**32 or args.workers<1:parser.error('Invalid seed/workers')
    os.chdir(Path(__file__).resolve().parent)
    output=(args.output or Path('results')/(args.model+'_'+args.method)).resolve()
    output.mkdir(parents=True,exist_ok=False)
    for name in ('states','weights','audits','logs'):(output/name).mkdir()
    config=dict(model=args.model,method=args.method,seed=args.seed,iterations=TOTAL if args.method!='M-est' else None,
        warmup=2000,log_shift=50.,training_days=300,test_months=30,
        initialization='equal weight',objective_auxiliary_curvature=0.,
        ssqp_hessian_policy='full-space CUTEst-style structured search with spectral clipping fallback',
        ssqp_hessian_spectral_bounds=[1e-3,1e3],
        ssqp_hessian_kappa_init=1.,ssqp_hessian_kappa_max=20.,
        ssqp_hessian_kappa_growth=2.,ssqp_hessian_max_trials=40,
        ssqp_hessian_active_tol=1e-4,ssqp_hessian_check='every update, including after warmup',
        sampling='MT19937 consecutive 100000-draw monthly blocks',
        psgd_averaging='all post-update iterates including warmup',workers=args.workers)
    (output/'config.json').write_text(json.dumps(config,indent=2))
    sources=list(Path('.').glob('*.py'))+list(Path('optimizers').glob('*.py'))+list(Path('utils').glob('*.py'))+list(Path('data').glob('*.csv'))
    (output/'source_manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},indent=2))
    started=time.perf_counter();rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(fit,(args.model,args.method,args.seed,w,str(output))):w for w in range(30)}
        for future in as_completed(futures):
            try:
                row=future.result();rows.append(row)
                print('%s %s: %d/30 months complete'%(args.model,args.method,len(rows)),flush=True)
            except Exception as exc:failures.append(dict(window=futures[future],error=str(exc)))
    summary=dict(complete=not failures,failures=failures,completed_months=len(rows),wall_time_sec=time.perf_counter()-started)
    if failures:
        (output/'summary.json').write_text(json.dumps(summary,indent=2));raise RuntimeError(str(failures))
    data,bounds,_=load_market()
    weights=np.array([np.load(output/'weights'/('%02d.npy'%w)) for w in range(30)])
    daily,monthly=portfolio_returns(data[:,1:],bounds,weights)
    metrics=portfolio_metrics(monthly,load_rf(),daily=daily)
    result=dict(model=args.model,method=args.method,**metrics)
    np.savez(output/'returns.npz',weights=weights,daily=daily,monthly=monthly)
    with (output/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result));writer.writeheader();writer.writerow(result)
    summary.update(result);(output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('\nReturn: %.6f%% | Max drawdown: %.6f%% | Sharpe: %.6f | Sortino: %.6f'%(
        metrics['cumulative_return'],100*metrics['max_drawdown'],metrics['sharpe'],metrics['sortino']))
    print('Saved to:',output)
if __name__=='__main__':main()
