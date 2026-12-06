"""Pack A exact GP updates; all arrays passed here are training labels or query inputs."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from sklearn.gaussian_process.kernels import Matern

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .plan_c_stage1_gp import gp_params, param, solve_gp, standardized
from .process_features import fit_gp, target_distribution

PC=-np.log(.05)
GRID=np.r_[0.,np.geomspace(1e-4,5.,60)]
JITTER=1e-6


def fit_base(xs,y,xq,thermal,ncal):
    gp=fit_gp(xs,y,material_axes=thermal)
    return query_base(gp,xq,ncal),gp_params(gp.gp)


def query_base(gp,xq,ncal):
    """Query a fitted source GP; calibration columns precede other queries."""
    mean,cov=target_distribution(gp,xq)
    kernel=gp.gp.kernel_
    lengths=kernel.k1.k2.length_scale[:5]
    u=(xq[:,:5]-gp.x_mean[:5])/gp.x_scale[:5]
    proc=Matern(lengths,nu=1.5)(u,u[:ncal])
    return dict(mean=mean,cross=cov[:,:ncal].copy(),diag=cov.diagonal().copy(),
                proc=proc,jitter=1e-8*gp.y_scale**2,noise=kernel.k2.noise_level*gp.y_scale**2)


class TargetUpdate:
    def __init__(self,base,ix,y,offset=False):
        self.base=base
        self.ix=ix
        self.cross=base["cross"][:,ix]
        self.proc=base["proc"][:,ix]
        self.offset=4. if offset else 0.
        self.residual=y-base["mean"][ix]
        self.train=self.cross[ix]+self.offset+np.eye(len(ix))*base["jitter"]
        self.train_proc=self.proc[ix]

    def nll(self,sigma):
        L,a=solve_gp(self.train+sigma**2*self.train_proc,self.residual)
        return .5*self.residual@a+np.log(np.diag(L[0])).sum()

    def optimum(self,grid_loss,rate):
        values=grid_loss+rate*GRID
        i=int(values.argmin())
        lo,hi=GRID[max(0,i-1)],GRID[min(i+1,len(GRID)-1)]
        fit=minimize_scalar(lambda s:self.nll(s)+rate*s,bounds=(lo,hi),method="bounded",
                            options={"xatol":1e-7})
        # Keep the exact endpoints (including the zero base model) in the comparison.
        sigma=min([0.,GRID[i],fit.x],key=lambda s:self.nll(s)+rate*s)
        return sigma,grid_loss[0]-self.nll(sigma)

    def predict(self,sigma):
        cross=self.cross+sigma**2*self.proc+self.offset
        L,a=solve_gp(self.train+sigma**2*self.train_proc,self.residual)
        mean=self.base["mean"]+cross@a
        var=self.base["diag"]-self.base["noise"]+sigma**2+self.offset
        var=var-np.einsum("ij,ji->i",cross,cho_solve(L,cross.T,check_finite=False))
        return mean,np.sqrt(np.maximum(var,0.))


def opt_status(fits):
    valid=[f for f in fits if np.isfinite(f.fun)]
    best=min(valid,key=lambda f:f.fun)
    return best,dict(converged=bool(best.success),successful_starts=sum(f.success for f in fits),
                     n_starts=len(fits),objective=float(best.fun),
                     optimizer_messages=" | ".join(str(f.message) for f in fits))


def mt_source(xs,y,tasks,xq,ncal):
    """Profile source task means; optimize unrestricted Cholesky, noise SDs and log ARD jointly."""
    xm,scale=standardized(xs)
    x,q=(xs-xm)/scale,(xq-xm)/scale
    m=int(tasks.max())+1
    H=np.eye(m)[tasks]
    eye=np.eye(len(y))
    ij=np.tril_indices(m)
    dist2=(x[:,None,:]-x[None,:,:])**2
    def factor(p):
        sq=3.*dist2*np.exp(-2*p[:5])
        rad=np.sqrt(sq.sum(axis=2))
        ex=np.exp(-rad)
        kernel=(1+rad)*ex
        root=np.zeros((m,m))
        root[ij]=p[5:-m]
        B=root@root.T+JITTER*np.eye(m)
        Bt=B[tasks[:,None],tasks]
        cov=Bt*kernel+np.diag(p[-m:][tasks]**2+JITTER)
        L=cho_factor(cov,lower=True,check_finite=False)
        invH=cho_solve(L,H,check_finite=False)
        mu=np.linalg.solve(H.T@invH,invH.T@y)
        residual=y-H@mu
        a=cho_solve(L,residual,check_finite=False)
        return L,a,residual,mu,root,B,Bt,kernel,sq,ex

    def objective(p):
        L,a,r,_,root,_,Bt,k,sq,ex=factor(p)
        G=cho_solve(L,eye,check_finite=False)-np.outer(a,a)
        gl=.5*np.einsum("ij,ijd->d",G*Bt*ex,sq)
        gb=(H.T@(G*k)@H@root)[ij]
        gn=p[-m:]*(H.T@np.diag(G))
        return .5*r@a+np.log(np.diag(L[0])).sum(),np.r_[gl,gb,gn]

    sd=np.array([y[tasks==i].std() for i in range(m)])
    bounds=[(np.log(.1),np.log(10.))]*5+[(None,None)]*(len(ij[0])+m)
    fits=[]
    for corr,ell in [(0.,1.),(.4,2.),(.8,4.)]:
        startroot=np.linalg.cholesky(np.outer(sd,sd)*(corr+(1-corr)*np.eye(m)))
        p=np.r_[np.full(5,np.log(ell)),startroot[ij],.25*sd]
        fits.append(minimize(objective,p,method="L-BFGS-B",bounds=bounds,jac=True,
                             options={"maxiter":250,"ftol":1e-10}))
    best,status=opt_status(fits)
    L,a,_,mu,_,B,*_=factor(best.x)
    root=np.linalg.cholesky(B)
    lengths=np.exp(best.x[:5])
    kernel=Matern(lengths,nu=1.5)
    ks=kernel(x,q)
    whitened=[]; trends=[]
    for j in range(m):
        cross=ks*root[tasks,j,None]
        whitened.append(solve_triangular(L[0],cross,lower=True,check_finite=False))
        trends.append(a@cross)
    V=np.array(whitened)
    pairs=list(zip(*np.triu_indices(m)))
    basis=[]; var=[]
    for i,j in pairs:
        projected=V[i].T@V[j][:,:ncal]
        if i!=j:
            projected+=V[j].T@V[i][:,:ncal]
        basis.append(projected)
        var.append((1+(i!=j))*np.sum(V[i]*V[j],axis=0))
    state=dict(k=kernel(q,q[:ncal]),F=np.column_stack(trends),basis=np.array(basis),
               var=np.array(var),pairs=np.array(pairs).T,m=m)
    diag=[param("length_"+str(i),v,.1,10.,log=True) for i,v in enumerate(lengths)]
    status.update(source_mean=mu.tolist(),source_B=B.tolist(),source_noise_var=(best.x[-m:]**2).tolist(),
                  source_B_condition=np.linalg.cond(B),lengths=lengths.tolist())
    return state,diag,status


def mt_target(state,ix,y):
    """Target row (a,t) of a free joint Cholesky factor, and task-specific noise SD n."""
    m=state["m"]
    i,j=state["pairs"]
    F=state["F"][ix]
    k=state["k"][:,ix]
    basis=state["basis"][:,:,ix]
    bk=basis[:,ix]
    eye=np.eye(len(y)); one=np.ones(len(y))
    def likelihood(p,details=False):
        a=p[:m]; t,n=p[-2:]
        signal=a@a+t*t
        pair=a[i]*a[j]
        cov=signal*k[ix]-np.einsum("p,pij->ij",pair,bk)+(n*n+JITTER)*eye
        L=cho_factor(cov,lower=True,check_finite=False)
        r=y-F@a
        u=cho_solve(L,one,check_finite=False)
        mu=u@r/u.sum()
        r=r-mu
        v=cho_solve(L,r,check_finite=False)
        if details:
            return mu,L,v,signal,pair,np.linalg.cond(cov)
        G=cho_solve(L,eye,check_finite=False)-np.outer(v,v)
        trace=np.sum(G*k[ix])
        grad=trace*a-F.T@v
        tmp=-.5*np.einsum("pkl,kl->p",bk,G)
        np.add.at(grad,i,tmp*a[j]);np.add.at(grad,j,tmp*a[i])
        return .5*r@v+np.log(np.diag(L[0])).sum(),np.r_[grad,t*trace,n*np.trace(G)]
    scale=max(y.std(),.1)
    fits=[]
    for a in [np.zeros(m),np.ones(m)*.4,np.ones(m)*-.4,np.linspace(-.6,.6,m),np.linspace(.6,-.6,m)]:
        fits.append(minimize(likelihood,np.r_[a*scale,scale,.25*scale],method="L-BFGS-B",jac=True,
                             options={"ftol":1e-10,"maxiter":220}))
    best,status=opt_status(fits)
    mu,L,v,signal,pair,cond=likelihood(best.x,True)
    cross=signal*k-np.einsum("p,pnk->nk",pair,basis)
    mean=mu+state["F"]@best.x[:m]+cross@v
    latent=signal-pair@state["var"]-np.einsum("ij,ji->i",cross,cho_solve(L,cross.T,check_finite=False))
    status.update(mu_t=mu,signal_var=signal,noise_var=best.x[-1]**2,innovation_var=best.x[-2]**2,
                  target_row=best.x[:m].tolist(),condition_number=cond,min_latent_variance=latent.min())
    diag=[param(name,value,0.,np.inf) for name,value in
          [("target_noise_sd",abs(best.x[-1])),("target_innovation_sd",abs(best.x[-2]))]]
    return mean,np.sqrt(np.maximum(latent,0)),status,diag
