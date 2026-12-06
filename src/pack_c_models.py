"""Pack C source likelihood, conditional target mixtures and candidate-only designs."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .pack_a_models import GRID, JITTER, PC, TargetUpdate
from .plan_c_stage1_gp import standardized

FULL="pshgp_fullbayes"
MAP="pshgp_map"
NO_SHARED="pshgp_noshared"
NO_THERM="pshgp_nothermal"
HALF="pshgp_lth_half"
DOUBLE="pshgp_lth_double"
VARIANTS=[FULL,NO_SHARED,NO_THERM,HALF,DOUBLE]
GRIDSPEC=np.r_[0.,np.geomspace(1e-4,8.,120)]
STARTS=[(1.,1.2,.2),(3.,.8,.8),(1.,.2,1.2),(3.,1.5,.05),(1.,.5,.5)]


def matern(radius):
    return (1+radius)*np.exp(-radius)


def source_fit(job):
    name,m,raw_x,y,tasks,target_x,thermal=job
    start=perf_counter()
    center,scale=standardized(raw_x)
    x=(raw_x-center)/scale
    q=(target_x-center)/scale
    n=len(x)
    same=tasks[:,None]==tasks
    factor={HALF:.5,DOUBLE:2.}.get(name,1.)
    ell_th=np.log(10)*factor
    materials=list(dict.fromkeys([*tasks,m]))
    zkernel=np.eye(len(materials))
    for i,a in enumerate(materials):
        for j,b in enumerate(materials[:i]):
            if name!=NO_THERM and a in thermal and b in thermal:
                dist=np.linalg.norm(thermal[a]-thermal[b])
                zkernel[i,j]=zkernel[j,i]=matern(np.sqrt(3)*dist/ell_th)
    ti=np.array([materials.index(t) for t in tasks])
    heat=zkernel[ti[:,None],ti]
    dz=np.moveaxis(3*(x[:,None,:]-x[None,:,:])**2,-1,0).copy()
    flat=dz.reshape((5,-1))
    eye=np.eye(n)
    def likelihood(p, details=False):
        lens=p[:5]; a,b,lognoise=p[5:]
        invlens=np.exp(-2*lens)
        rad=np.sqrt((invlens@flat).reshape(n,n))
        decay=np.exp(-rad); proc=(1+rad)*decay
        amp=a*a+b*b*heat
        C=amp*proc+4*same+(np.exp(2*lognoise)+JITTER)*eye
        chol=cho_factor(C,lower=True,check_finite=False)
        h=cho_solve(chol,np.ones(n),check_finite=False)
        mean=h@y/h.sum()
        res=y-mean
        alpha=cho_solve(chol,res,check_finite=False)
        if details:
            return C,chol,alpha,mean
        deriv=.5*(cho_solve(chol,eye,check_finite=False)-np.outer(alpha,alpha))
        grad_l=invlens*(flat@(deriv*amp*decay).ravel())
        grad=np.r_[grad_l,2*a*np.sum(deriv*proc),2*b*np.sum(deriv*proc*heat)+PC,
                   2*np.exp(2*lognoise)*np.trace(deriv)]
        return .5*res@alpha+np.log(np.diag(chol[0])).sum()+PC*b,grad
    bounds=[(np.log(.1),np.log(10.))]*5+[(0.,0. if name==NO_SHARED else 10.),(0.,10.),
                                          (np.log(.001),np.log(5.))]
    fits=[]
    for i,(ell,a,b) in enumerate([*STARTS,(1.,1.2,0.)]):
        box=bounds.copy()
        if i==len(STARTS):
            box[6]=(0.,0.)
        fit=minimize(likelihood,np.r_[np.full(5,np.log(ell)),0. if name==NO_SHARED else a,b,np.log(.3)],
            method="L-BFGS-B",jac=True,bounds=box,options={"maxiter":400,"ftol":1e-11})
        fits.append(fit)
    best=min(fits,key=lambda r:r.fun)
    C,L,alpha,mean=likelihood(best.x,True)
    lengths=np.exp(best.x[:5]); a,b=best.x[5:7]; noise=np.exp(best.x[-1])
    proc=matern(np.sqrt(3)*cdist(q/lengths,q/lengths))
    cross=matern(np.sqrt(3)*cdist(q/lengths,x/lengths))*(a*a+b*b*zkernel[materials.index(m),ti])
    prior=(a*a+b*b)*proc+4
    whiten=solve_triangular(L[0],cross.T,lower=True,check_finite=False)
    base=dict(mean=mean+cross@alpha,cov=prior-whiten.T@whiten,proc=proc,noise=noise**2)
    joint=dict(C=C,cross=cross,prior=prior,y=y,mu=mean)
    diag=dict(material=m,model=name,ell_th=ell_th if name!=NO_THERM else np.nan,mu0=mean,
              sigma0=a,sigma_delta=b,v=a*a+b*b,omega=b*b/(a*a+b*b) if a*a+b*b>0 else np.nan,
              sigma_eps=noise,condition=np.linalg.cond(C),objective=best.fun,converged=best.success,
              successful_starts=sum(bool(f.success) for f in fits),n_starts=len(fits),best_start=next(i for i,f in enumerate(fits) if f is best),
              starts_messages=" | ".join(str(f.message) for f in fits),start_objectives=",".join(str(f.fun) for f in fits))
    names=[f"ell_{i+1}" for i in range(5)]+["sigma0","sigma_delta","sigma_eps"]
    for i,nm in enumerate(names):
        if i<5:
            diag[nm]=lengths[i]
        lo,hi=bounds[i]
        diag[nm+"_lower"]=int(lo<hi and abs(best.x[i]-lo)<=1e-5)
        diag[nm+"_upper"]=int(lo<hi and abs(best.x[i]-hi)<=1e-5)
    diag["runtime_ms"]=1000*(perf_counter()-start)
    return name,base,joint if name==FULL else None,diag


def subset(base,ix):
    return dict(mean=base["mean"][ix],cov=base["cov"][np.ix_(ix,ix)],
                proc=base["proc"][np.ix_(ix,ix)],noise=base["noise"])


class Conditional:
    """Diagonalize the target covariance pencil once per calibration set."""
    optimum=TargetUpdate.optimum

    def __init__(self,base,ix,y):
        self.base=base
        self.ix=np.asarray(ix,dtype=int)
        ix=self.ix
        self.res=y-base["mean"][ix]
        if len(ix):
            core=base["cov"][np.ix_(ix,ix)]+base["noise"]*np.eye(len(ix))
            self.ev,self.T=eigh(base["proc"][np.ix_(ix,ix)],core,check_finite=False)
            self.ev=np.maximum(self.ev,0.)
            self.r=self.res@self.T

    def losses(self,grid):
        if not len(self.ix):
            return np.zeros(len(grid))
        d=grid[:,None]**2*self.ev
        return .5*(np.sum(self.r**2/(1+d),axis=1)+np.log1p(d).sum(1))

    def nll(self,s):
        return self.losses(np.array([s]))[0]

    def weights(self,grid,mode):
        losses=self.losses(grid)
        if mode==MAP:
            s=self.optimum(losses,PC)[0] if len(self.ix) else 0.
            return np.array([s]),np.ones(1)
        trap=.5*np.r_[grid[1]-grid[0],grid[2:]-grid[:-2],grid[-1]-grid[-2]]
        logw=np.log(trap)-losses-PC*grid
        return grid,np.exp(logw-logsumexp(logw))

    def predict(self,query,grid,mode,covariance=False):
        sig,w=self.weights(grid,mode)
        s2=sig[:,None,None]**2
        b=self.base
        mu=np.broadcast_to(b["mean"][query],(len(w),len(query))).copy()
        if covariance:
            var=b["cov"][np.ix_(query,query)]+s2*b["proc"][np.ix_(query,query)]
        else:
            var=b["cov"].diagonal()[query]+s2[:,:,0]
        if len(self.ix):
            inds=np.ix_(query,self.ix)
            cross=b["cov"][inds]@self.T+s2*(b["proc"][inds]@self.T)
            den=1+s2*self.ev
            mu+=(cross/den)@self.r
            if covariance:
                var-= (cross/den)@cross.transpose(0,2,1)
            else:
                var-=np.einsum("gni,gni->gn",cross/den,cross)
        if covariance:
            mean=w@mu
            centered=mu-mean
            return mean,np.einsum("g,gij->ij",w,var)+centered.T@(w[:,None]*centered)
        return w,mu,np.sqrt(np.maximum(var,0.)+b["noise"])


def nesting(j,base,ix,y,test):
    cs=j["cross"][ix]
    train=np.block([[j["C"],cs.T],[cs,j["prior"][np.ix_(ix,ix)]+base["noise"]*np.eye(len(ix))]])
    cross=np.column_stack([j["cross"][test],j["prior"][np.ix_(test,ix)]])
    L=cho_factor(train,lower=True,check_finite=False)
    mu=j["mu"]+cross@cho_solve(L,np.r_[j["y"],y]-j["mu"],check_finite=False)
    v=j["prior"].diagonal()[test]-np.sum(solve_triangular(L[0],cross.T,lower=True,check_finite=False)**2,axis=0)
    obj=Conditional(base,ix,y)
    # Evaluate the exact zero component, independently from the MAP or quadrature weights.
    _,means,sd=obj.predict(test,np.array([0.,1.]),FULL)
    dm=np.max(abs(mu-means[0]))
    dv=np.max(abs(np.sqrt(np.maximum(0.,v))-np.sqrt(np.maximum(0.,sd[0]**2-base["noise"]))))
    assert max(dm,dv)<1e-9,(dm,dv)
    return dm,dv
