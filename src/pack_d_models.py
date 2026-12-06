"""Single-scale UPS-HGP and the registered target grid for Pack D."""
import json
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import cdist

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .pack_c_models import Conditional, JITTER, PC, matern
from .plan_c_stage1_gp import standardized

FULL="upshgp_fullbayes"
MAP="upshgp_map"
INDEP="upshgp_cfrp_indep"
HALF="upshgp_lth_half"
DOUBLE="upshgp_lth_double"
FACTORS={FULL:1.,HALF:.5,DOUBLE:2.}
GRID=np.r_[0.,np.geomspace(1e-4,8.,120)]
AUDIT_GRID=np.r_[0.,np.geomspace(1e-4,12.,240)]
STARTS=[(1.,1.,.2),(1.,2.5,.5),(2.5,1.,.5),(2.5,2.5,.2),(4.,2.5,.5)]
BOUNDS=np.log([(0.1,10.)]*5+[(.001,10.),(.001,5.)])


class TargetPosterior(Conditional):
    def weights(self,grid,mode):
        if mode!=MAP:
            return super().weights(grid,mode)
        if not len(self.ix):
            return np.zeros(1),np.ones(1)
        values=self.losses(grid)+PC*grid
        i=values.argmin()
        def objective(s):
            return self.nll(s)+PC*s
        fit=minimize_scalar(objective,bounds=(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]),
                            method="bounded",options={"xatol":1e-7})
        optimum=min([grid[i],fit.x,grid[0],grid[-1]],key=objective)
        return np.array([optimum]),np.ones(1)


def thermal_kernel(material,sources,refs,factor):
    ell=np.log(10.)*factor
    z=np.stack([refs[s] for s in sources])
    source=matern(np.sqrt(3.)*cdist(z,z)/ell)
    if material in refs:
        cross=matern(np.sqrt(3.)*np.linalg.norm(z-refs[material],axis=1)/ell)
    else:
        w=np.full(len(z),1/len(z))
        cross=source@w
    extended=np.block([[source,cross[:,None]],[cross[None,:],np.ones((1,1))]])
    schur=1-cross@np.linalg.solve(source,cross)
    eig=np.linalg.eigvalsh(extended)[0]
    assert eig>0 and schur>0
    if material not in refs:
        assert abs(schur-(1-w@source@w))<1e-12
    return source,cross,dict(min_eigenvalue=eig,schur=schur,cross_kernel=json.dumps(cross.tolist()),
                             source_order=json.dumps(sources),ell_th=ell)


def fit_source(job):
    model,material,raw_x,y,tasks,query,names,source_kernel,cross_kernel,kdiag=job
    start=perf_counter()
    center,scale=standardized(raw_x)
    x=(raw_x-center)/scale
    q=(query-center)/scale
    index=np.array([names.index(t) for t in tasks])
    heat=source_kernel[np.ix_(index,index)]
    same=(index[:,None]==index)
    n=len(y); eye=np.eye(n)
    flat=np.moveaxis(3*(x[:,None,:]-x[None,:,:])**2,-1,0).reshape((5,-1)).copy()

    def objective(p,details=False):
        invlens=np.exp(-2*p[:5])
        sf2,noise=np.exp(2*p[5:])
        radii=np.sqrt((invlens@flat).reshape(n,n))
        exp=np.exp(-radii)
        signal=sf2*heat*(1+radii)*exp
        cov=signal+4*same+(noise+JITTER)*eye
        chol=cho_factor(cov,lower=True,check_finite=False)
        h=cho_solve(chol,np.ones(n),check_finite=False)
        mean=(h@y)/h.sum()
        residual=y-mean
        alpha=cho_solve(chol,residual,check_finite=False)
        if details:
            return cov,chol,mean,alpha
        derivative=.5*(cho_solve(chol,eye,check_finite=False)-np.outer(alpha,alpha))
        grad_l=invlens*(flat@(derivative*sf2*heat*exp).ravel())
        return (.5*residual@alpha+np.log(chol[0].diagonal()).sum(),
                np.r_[grad_l,2*np.sum(derivative*signal),2*noise*np.trace(derivative)])

    fits=[minimize(objective,np.log([ell]*5+[a,b]),jac=True,method="L-BFGS-B",bounds=BOUNDS,
                   options={"maxiter":400,"ftol":1e-11}) for ell,a,b in STARTS]
    finite=[i for i,f in enumerate(fits) if np.isfinite(f.fun)]
    converged=[i for i in finite if fits[i].success]
    selected=min(converged or finite,key=lambda i:fits[i].fun)
    best=fits[selected]
    C,L,mu,alpha=objective(best.x,True)
    params=np.exp(best.x)
    lengths=params[:5]; sf,eps=params[5:]
    proc=matern(np.sqrt(3.)*cdist(q/lengths,q/lengths))
    cross=sf**2*matern(np.sqrt(3.)*cdist(q/lengths,x/lengths))*cross_kernel[index]
    prior=sf**2*proc+4
    whiten=solve_triangular(L[0],cross.T,lower=True,check_finite=False)
    base=dict(mean=mu+cross@alpha,cov=prior-whiten.T@whiten,proc=proc,noise=eps**2)
    joint=dict(C=C,cross=cross,prior=prior,y=y,mu=mu) if model==FULL else None
    row=dict(material=material,model=model,mu0=mu,sigma_f=sf,sigma_eps=eps,condition=np.linalg.cond(C),
             converged=bool(best.success),selected_start=selected,successful_starts=len(converged),
             fallback=not bool(converged),objective=best.fun,
             starts=json.dumps([dict(success=bool(f.success),objective=float(f.fun),iterations=int(f.nit),
                                     message=str(f.message)) for f in fits]),**kdiag)
    for i,name in enumerate([f"ell_{j+1}" for j in range(5)]+["sigma_f","sigma_eps"]):
        row[name]=params[i]
        row[name+"_lower_hit"]=int(abs(best.x[i]-BOUNDS[i,0])<1e-5)
        row[name+"_upper_hit"]=int(abs(best.x[i]-BOUNDS[i,1])<1e-5)
    row["runtime_ms"]=(perf_counter()-start)*1000
    return model,base,joint,row
