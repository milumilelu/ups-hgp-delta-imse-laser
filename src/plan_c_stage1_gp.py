"""Exact Gaussian likelihoods for Stage 1. All priors/bounds are serialized by fit."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .plan_c_stage0_contract import SEED

PRIOR = dict(length_bounds=[0.1,30.],legacy_length_bounds=[0.1,10.],gp_variance_bounds=[1e-4,100.],
    gp_restarts=3,jitter=1e-8, nu=1.5, b0_sd=2., weight_sd=1., c1_var_center=.5,
    log_var_sd=1.5,log_noise_sd=.5,c2_rho_sd=.5,c2_rho_max=.98,
    target_log_variance_bounds=[-12.,8.],c2_cholesky_z_bounds=[-10.,10.],
    source_B_log_diag_bounds=[-5.,3.],source_B_offdiag_bounds=[-10.,10.],
    source_log_noise_bounds=[-12.,6.], target_starts=5,source_B_starts=3,hit_log_atol=1e-5,
    c2_signal_prior="log target signal variance centered on mean source B diagonal",
    c2_source_B="unconstrained signed source offdiagonal, Cholesky positive log diagonal; GLS profile means",
    c2_target="rho=Lcorr z/sqrt(1+z'z); SLSQP restricts rho to [0,.98], independent Cholesky complement",
    c1_map="L-BFGS-B joint MAP on beta and log variances; priors defined on logs; weights nonnegative",
    c1_starts="weight sums 0,.25,.75,1.5,2; signal multipliers .5,1,2,1,.5",
    c2_starts="equal feasible initial correlations 0,.15,.35,.55,.75 capped at .85 times ellipsoid radius",
    source_kernel_only="source signal and noise frozen in log-depth units, intercept=target sample log mean")


def gp_fit(x,y):
    kernel = ConstantKernel(1.,(1e-4,100.))*Matern(np.ones(x.shape[1]),(.1,30.),nu=1.5)+WhiteKernel(.1,(1e-4,100.))
    return GaussianProcessRegressor(kernel=kernel,alpha=1e-8,n_restarts_optimizer=3,
                                   normalize_y=False,random_state=SEED).fit(x,y)


def gp_params(gp):
    rows=[]
    for h in gp.kernel_.hyperparameters:
        if h.fixed:
            continue
        values=np.atleast_1d(gp.kernel_.get_params()[h.name])
        for i,(v,(lo,hi)) in enumerate(zip(values,h.bounds)):
            rows.append(param(h.name+("["+str(i)+"]" if len(values)>1 else ""),v,lo,hi,log=True))
    return rows


def param(name,v,lo,hi,log=False):
    x,l,h=(np.log([v,lo,hi]) if log else (v,lo,hi))
    return dict(parameter=name,value=v,lower=lo,upper=hi,
                hit_lower=int(abs(x-l)<=1e-5),hit_upper=int(abs(x-h)<=1e-5))


def standardized(x):
    mean=x.mean(0)
    scale=x.std(0)
    scale[scale==0]=1.
    return mean,scale


def solve_gp(K,y):
    L=cho_factor(K,lower=True,check_finite=False)
    a=cho_solve(L,y,check_finite=False)
    return L,a


def inner_setup(xs, ys, tasks, xall, names, prefix):
    xm,sc=standardized(xs)
    sx=(xs-xm)/sc
    tx=(xall-xm)/sc
    offsets=np.array([ys[tasks==i].mean() for i in range(len(names))])
    centered=ys-offsets[tasks]
    diagnostics=[]
    trends=[]
    for i,name in enumerate(names):
        use=tasks==i
        scale=max(ys[use].std(),1e-8)
        gp=gp_fit(sx[use],centered[use]/scale)
        diagnostics.extend(dict(model=prefix+"_source_"+name,**r) for r in gp_params(gp))
        trends.append(gp.predict(tx)*scale)
    scale=max(centered.std(),1e-8)
    gp=gp_fit(sx,centered/scale)
    diagnostics.extend(dict(model=prefix+"_pooled_process",**r) for r in gp_params(gp))
    process=gp.kernel_.k1.k2
    state=dict(H=np.column_stack([np.ones(len(tx)),*trends]),center=ys.mean(),
        noise=gp.kernel_.k2.noise_level*scale**2,signal=gp.kernel_.k1.k1.constant_value*scale**2,
        # All calibration slots precede the test and monotonicity grid.
        k=process(tx,tx[:40]),xm=xm,scale=sc,lengths=process.length_scale)
    return state,diagnostics,process,sx,tx


def choose_result(results, feasible=lambda r: True):
    valid=[r for r in results if np.isfinite(r.fun) and feasible(r)]
    successful=[r for r in valid if r.success]
    return min(successful or valid,key=lambda r:r.fun)


def c1(state,ix,y):
    H,k=state["H"],state["k"][:,ix]
    h,K=H[ix],k[ix]
    ey=np.eye(len(y))
    center=state["center"]
    noise0=np.log(state["noise"])
    def objective(p):
        b=p[:-2]
        v,n=np.exp(p[-2:])
        residual=y-h@b
        L,a=solve_gp(v*K+(n+1e-8)*ey,residual)
        G=cho_solve(L,ey,check_finite=False)-np.outer(a,a)
        shift=b.copy()
        shift[0]-=center
        precision=np.ones(len(b)); precision[0]=.25
        dv=(p[-2]-np.log(.5))/1.5**2
        dn=(p[-1]-noise0)/.5**2
        loss=.5*(residual@a+np.dot(precision*shift,shift))+np.log(np.diag(L[0])).sum()
        loss+=.5*(dv*(p[-2]-np.log(.5))+dn*(p[-1]-noise0))
        grad=np.r_[-h.T@a+precision*shift, .5*v*np.sum(G*K)+dv,.5*n*np.trace(G)+dn]
        return loss,grad
    M=h.shape[1]-1
    bounds=[(None,None)]+[(0,None)]*M+[(-12,8)]*2
    fits=[minimize(objective,np.r_[y.mean(),np.full(M,w/M),np.log(.5*mul),noise0],jac=True,
                   method="L-BFGS-B",bounds=bounds,options={"ftol":1e-11,"maxiter":300})
          for w,mul in zip([0,.25,.75,1.5,2],[.5,1,2,1,.5])]
    r=choose_result(fits)
    b=r.x[:-2]; v,n=np.exp(r.x[-2:])
    L,a=solve_gp(v*K+(n+1e-8)*ey,y-h@b)
    cross=v*k
    mean=H@b+cross@a
    var=v-np.einsum("ij,ji->i",cross,cho_solve(L,cross.T,check_finite=False))
    diag=[param("log_signal_var",r.x[-2],-12,8),param("log_noise_var",r.x[-1],-12,8)]
    return mean,np.sqrt(np.maximum(var,0)),H[:,1:]@b[1:],dict(b0=b[0],sigma_delta=np.sqrt(v),
         sigma_epsilon=np.sqrt(n),objective=r.fun,converged=bool(r.success),successful_starts=sum(f.success for f in fits)),b[1:],diag


def source_icm(process,sx,tx,y,tasks,names,noise0,correlation_cap=None):
    M=len(names); n=len(y); eye=np.eye(n)
    E=np.eye(M)[tasks]
    indices=np.tril_indices(M)
    diag=indices[0]==indices[1]
    K=process(sx)
    bounds=[(-5,3) if d else (-10,10) for d in diag]+[(-12,6)]*M
    def unpack(p):
        Broot=np.zeros((M,M)); a=p[:-M].copy(); a[diag]=np.exp(a[diag])
        Broot[indices]=a
        B=Broot@Broot.T
        if correlation_cap is not None:
            B=correlation_cap*B+(1-correlation_cap)*np.diag(np.diag(B))
        return Broot,B,np.exp(p[-M:])
    def factors(p):
        root,B,noise=unpack(p)
        A=K*B[tasks[:,None],tasks]+np.diag(noise[tasks]+1e-8)
        L=cho_factor(A,lower=True,check_finite=False)
        invE=cho_solve(L,E,check_finite=False)
        mu=np.linalg.solve(E.T@invE,invE.T@y)
        residual=y-E@mu
        a=cho_solve(L,residual,check_finite=False)
        return L,mu,a,residual,root,B,noise
    def obj(p):
        L,mu,a,residual,root,B,noise=factors(p)
        G=cho_solve(L,eye,check_finite=False)-np.outer(a,a)
        score=E.T@(G*K)@E
        penalty=0.
        if correlation_cap is not None:
            scale=np.sqrt(np.outer(np.diag(B),np.diag(B)))
            off=B/scale-np.eye(M)
            penalty=.25*np.sum(off**2)
            score+=off/scale-np.diag((off**2).sum(axis=1)/np.diag(B))
            score=correlation_cap*score+(1-correlation_cap)*np.diag(np.diag(score))
        grad_L=(score@root)[indices]; grad_L[diag]*=np.diag(root)
        grad_noise=.5*noise*(E.T@np.diag(G))
        return .5*residual@a+np.log(np.diag(L[0])).sum()+penalty,np.r_[grad_L,grad_noise]
    starts=[]
    for corr in (0.,.4,.8):
        std=np.array([y[tasks==i].std() for i in range(M)])
        root=np.linalg.cholesky(np.outer(std,std)*((1-corr)*np.eye(M)+corr))
        p=root[indices].copy(); p[diag]=np.log(p[diag])
        starts.append(minimize(obj,np.r_[p,np.full(M,np.log(noise0))],bounds=bounds,
                               method="L-BFGS-B",jac=True,options={"ftol":1e-10}))
    r=choose_result(starts)
    L,mu,a,_,root,B,noise=factors(r.x)
    sd=np.sqrt(np.diag(B))
    Kxs=process(sx,tx)
    V=[]; trends=[]
    for i in range(M):
        cross=Kxs*((tasks==i)*sd[i])[:,None]
        V.append(solve_triangular(L[0],cross,lower=True,check_finite=False))
        trends.append(a@cross)
    # Only target-to-calibration columns and same-point variances are needed in each draw.
    pairs=[(i,j) for i in range(M) for j in range(i,M)]
    basis=[]; variance=[]
    for i,j in pairs:
        mat=V[i].T@V[j][:,:40]
        if i!=j: mat+=V[j].T@V[i][:,:40]
        basis.append(mat);variance.append((1+(i!=j))*np.sum(V[i]*V[j],axis=0))
    names_p=["L_%s_%s"%(names[i],names[j]) for i,j in zip(*indices)]+["log_noise_"+s for s in names]
    diagnostics=[dict(model="icm_source_block",**param(name,v,*b)) for name,v,b in zip(names_p,r.x,bounds)]
    state=dict(F=np.column_stack(trends),basis=np.array(basis),variance=np.array(variance),
        pairs=np.array(pairs).T,chol=np.linalg.cholesky(B/np.outer(sd,sd)),noise=np.mean(noise),
        signal=np.mean(sd**2),center=y.mean(),k=process(tx,tx[:40]))
    meta=dict(source_names=names,B=B.tolist(),means=mu.tolist(),noise_variances=noise.tolist(),
              converged=bool(r.success),objective=float(r.fun))
    if correlation_cap is not None:
        corr=B/np.outer(sd,sd)
        meta.update(correlation=corr.tolist(),correlation_eigenvalues=np.linalg.eigvalsh(corr).tolist())
        for i,j in zip(*np.tril_indices(M,-1)):
            diagnostics.append(dict(model="icm_source_block",**param(
                f"corr_{names[i]}_{names[j]}",corr[i,j],-correlation_cap,correlation_cap)))
    return state,diagnostics,meta


def c2(state,ix,y):
    F,base=state["F"],state["k"][:,ix]
    M=F.shape[1]; eye=np.eye(len(y))
    U=state["chol"]; i,j=state["pairs"]
    mats=state["basis"][:,ix][:,:,ix]
    scales0=np.log([state["signal"],state["noise"]])
    def rho_and_jac(z):
        den=np.sqrt(1+z@z)
        return U@z/den, U@(np.eye(M)-np.outer(z,z)/den**2)/den
    def decode(p):
        v,n=np.exp(p[1:3]);sd=np.sqrt(v)
        rho,J=rho_and_jac(p[3:])
        return v,n,sd,rho,J,rho[i]*rho[j]
    def obj(p):
        v,n,sd,rho,J,pair=decode(p)
        C=base[ix]-np.einsum("p,pkl->kl",pair,mats)
        trend=sd*F[ix]@rho
        res=y-p[0]-trend
        L,a=solve_gp(v*C+(n+1e-8)*eye,res)
        G=cho_solve(L,eye,check_finite=False)-np.outer(a,a)
        shifts=p[1:3]-scales0
        prec=np.array([1/1.5**2,4.])
        b=p[0]-state["center"]
        loss=.5*(res@a+b*b/4+np.dot(prec*shifts,shifts)+rho@rho/.5**2)+np.log(np.diag(L[0])).sum()
        gm=-.5*v*np.einsum("pkl,kl->p",mats,G)
        gr=-sd*F[ix].T@a+rho/.5**2
        np.add.at(gr,i,gm*rho[j]);np.add.at(gr,j,gm*rho[i])
        grad=np.r_[-a.sum()+b/4,.5*(v*np.sum(G*C)-trend@a)+prec[0]*shifts[0],
                   .5*n*np.trace(G)+prec[1]*shifts[1],J.T@gr]
        return loss,grad
    def constraints(p):
        r,_=rho_and_jac(p[3:]);return np.r_[r,.98-r]
    def constraint_jac(p):
        _,J=rho_and_jac(p[3:]);return np.column_stack([np.zeros((2*M,3)),np.vstack([J,-J])])
    fits=[]
    direction=np.linalg.solve(U,np.ones(M))
    for start in (0,.15,.35,.55,.75):
        a=direction*min(start,.85/np.linalg.norm(direction))
        z=a/np.sqrt(1-a@a)
        fits.append(minimize(obj,np.r_[y.mean(),scales0,z],jac=True,method="SLSQP",
            bounds=[(None,None),(-12,8),(-12,8)]+[(-10,10)]*M,
            constraints={"type":"ineq","fun":constraints,"jac":constraint_jac},
            options={"ftol":1e-9,"maxiter":200}))
    r=choose_result(fits,lambda f:constraints(f.x).min()>=-1e-7)
    v,n,sd,rho,J,pair=decode(r.x)
    cross=v*(base-np.einsum("p,pnk->nk",pair,state["basis"][:,:,ix]))
    L,a=solve_gp(cross[ix]+(n+1e-8)*eye,y-r.x[0]-sd*F[ix]@rho)
    trend=sd*F@rho
    mean=r.x[0]+trend+cross@a
    var=v*(1-pair@state["variance"])-np.einsum("ij,ji->i",cross,cho_solve(L,cross.T,check_finite=False))
    diagnostics=[param("log_signal_var",r.x[1],-12,8),param("log_noise_var",r.x[2],-12,8)]
    diagnostics.extend(param("chol_z_"+str(i),z,-10,10) for i,z in enumerate(r.x[3:]))
    diagnostics.extend(param("rho_"+str(i),v,0,.98) for i,v in enumerate(rho))
    return mean,np.sqrt(np.maximum(var,0)),trend,dict(mu_t=r.x[0],sigma_t=sd,sigma_epsilon=np.sqrt(n),
        objective=r.fun,converged=bool(r.success),successful_starts=sum(f.success for f in fits)),rho,diagnostics
