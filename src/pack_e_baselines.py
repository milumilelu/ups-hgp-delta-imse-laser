"""Published transfer baselines in the frozen source-standardized physical coordinates."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeRegressor

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .pack_d_models import BOUNDS, JITTER, STARTS
from .pack_c_models import matern

AR, LV, AT, TREE = "pub_mfgp_tl", "pub_lvgp", "pub_atgp", "pub_tradaboost_r2"
METHODS = [AR, LV, AT, TREE]


def likelihood(cov, y, profile=False):
    L = cho_factor(cov, lower=True, check_finite=False)
    if profile:
        h = cho_solve(L, np.ones(len(y)), check_finite=False)
        offset = h @ y / h.sum()
    else:
        offset = 0.
    residual = y - offset
    alpha = cho_solve(L, residual, check_finite=False)
    obj = .5 * residual @ alpha + np.log(L[0].diagonal()).sum()
    return obj, L, alpha, offset


def sensitivity(L, alpha):
    return .5 * (cho_solve(L, np.eye(len(alpha)), check_finite=False) - np.outer(alpha, alpha))


def optimize(fun, starts, bounds):
    fits = [minimize(fun, p, method="L-BFGS-B", jac=True, bounds=bounds,
                     options=dict(ftol=1e-11, maxiter=400)) for p in starts]
    good = [f for f in fits if f.success]
    best = min(good or fits, key=lambda f: f.fun)
    return best.x, dict(converged=bool(best.success), successful_starts=len(good),
                        starts=len(fits), objective=best.fun, iterations=best.nit)


def positions(theta, count):
    z = np.zeros((count, 2))
    z[1, 0] = theta[0]
    z[2:] = theta[1:].reshape(-1, 2)
    return z


def source_gp(method, x, y, groups, query):
    start = perf_counter()
    n, M = len(y), int(groups.max()) + 1
    same = groups[:, None] == groups
    eye = np.eye(n)
    flat = np.moveaxis(3*(x[:, None]-x)**2, -1, 0).reshape(5, -1).copy()
    free = [(1, 0)] + [(j, a) for j in range(2, M) for a in range(2)]
    extra = {AR: [], AT: [(0., .99)], LV: [(0., 5.)]+[(-5., 5.)]*(len(free)-1)}[method]
    def objective(p, details=False):
        inv = np.exp(-2*p[:5])
        sf2, noise = np.exp(2*p[5:7])
        r = np.sqrt((inv @ flat).reshape(n, n))
        if method == LV:
            z = positions(p[7:], M)
            corr = np.exp(-cdist(z, z, "sqeuclidean"))[np.ix_(groups, groups)]
        elif method == AT:
            corr = np.where(same, 1., p[7])
        else:
            corr = 1.
        kernel = sf2*matern(r)
        signal = kernel*corr
        obj, L, a, mu = likelihood(signal + (4*same if method == AT else 0.) + (noise+JITTER)*eye, y, True)
        if details:
            return L, a, mu
        grad = sensitivity(L, a)
        g = list(inv*(flat @ (grad*sf2*np.exp(-r)*corr).ravel()))
        g.extend([2*(grad*signal).sum(), 2*noise*np.trace(grad)])
        if method == AT:
            g.append((grad*kernel*~same).sum())
        if method == LV:
            for j, axis in free:
                ix = groups == j
                g.append(-4*((grad*signal)[ix]*(z[j, axis]-z[groups, axis])).sum())
        return obj, np.asarray(g)

    starts = []
    for i, (ell, sf, eps) in enumerate(STARTS):
        ext = []
        if method == AT:
            ext = [.1+.18*i]
        if method == LV:
            ext = [.35+.4*i]+([.15+.2*i, .5+.2*i] if M==3 else [])
        starts.append(np.r_[np.log([ell]*5+[sf,eps]), ext])
    p, diag = optimize(objective, starts, list(BOUNDS)+extra)
    L, a, mu = objective(p, True)
    ell = np.exp(p[:5])
    sf2, noise = np.exp(2*p[5:7])
    r = np.sqrt(3.)*cdist(query/ell, query/ell)
    prior = sf2*matern(r)
    cross = sf2*matern(np.sqrt(3.)*cdist(query/ell, x/ell))
    diag.update(mu0=mu, sigma_f=np.sqrt(sf2), sigma_eps=np.sqrt(noise),
                **{f"ell_{i+1}": v for i,v in enumerate(ell)})
    if method == LV:
        z = positions(p[7:], M)
        blocks = [cross*(groups == j) for j in range(M)]
        ws = np.array([solve_triangular(L[0], c.T, lower=True, check_finite=False) for c in blocks])
        products = np.array([[u.T @ v for v in ws] for u in ws])
        base = dict(z=z, trend=np.column_stack([c@a for c in blocks]), products=products, prior=prior)
        diag["source_latent"] = str(z.tolist())
    else:
        w = solve_triangular(L[0], cross.T, lower=True, check_finite=False)
        reduction = w.T@w
        if method == AR:
            base = dict(trend=mu+cross@a, cov=prior-reduction, radii=r)
        else:
            base = dict(trend=cross@a, reduction=reduction, prior=prior+4.,
                        limit=.99*np.sqrt((1+(M-1)*p[7])/M))
            diag["lambda_source"] = p[7]
    diag["ms"] = 1000*(perf_counter()-start)
    return dict(**base, mu=mu, noise=noise), diag


def frozen_main(x,y,groups,q,row,thermal,cross_weights):
    ell = np.array([row[f"ell_{i}"] for i in range(1,6)])
    sf2, noise = row.sigma_f**2, row.sigma_eps**2
    def k(a,b):
        return matern(np.sqrt(3.)*cdist(a/ell,b/ell))
    cov = sf2*k(x,x)*thermal[np.ix_(groups,groups)] + 4*(groups[:,None]==groups)
    L = cho_factor(cov+(noise+JITTER)*np.eye(len(x)), lower=True,check_finite=False)
    cross = sf2*k(q,x)*cross_weights[groups]
    w = solve_triangular(L[0],cross.T,lower=True,check_finite=False)
    proc = k(q,q)
    return dict(mean=row.mu0+cross@cho_solve(L,y-row.mu0,check_finite=False),
                cov=sf2*proc+4-w.T@w, proc=proc, noise=noise)


def predict_conditional(y, mean, cov, noise, n):
    L = cho_factor(cov[:n,:n]+noise*np.eye(n), lower=True,check_finite=False)
    cross = cov[n:,:n]
    w = solve_triangular(L[0],cross.T,lower=True,check_finite=False)
    prediction = mean[n:]+cross@cho_solve(L,y-mean[:n],check_finite=False)
    sd = np.sqrt(np.maximum(cov.diagonal()[n:]-(w*w).sum(0),0.)+noise)
    return prediction,sd


def fit_target(method,b,ix,y,test):
    start=perf_counter()
    n=len(y)
    eye=np.eye(n)
    ids=np.r_[ix,test]
    train=np.ix_(ix,ix)
    joint=np.ix_(ids,ids)
    if method == AR:
        m, v, r = b["trend"][ix], b["cov"][train], b["radii"][train]
        def fun(p, details=False):
            rho=p[0]
            amp, c, noise=np.exp(p[1:])**[2,1,2]
            d=r/c
            kernel=amp*matern(d)
            obj,L,a,offset=likelihood(rho**2*v+kernel+noise*eye,y-rho*m,True)
            if details:
                return offset
            g=sensitivity(L,a)
            return obj,np.array([2*rho*(g*v).sum()-m@a,2*(g*kernel).sum(),
                                 (g*amp*d**2*np.exp(-d)).sum(),2*noise*np.trace(g)])
        bounds=[(-2.,3.)]+list(np.log([[.001,5.],[.25,4.],[.02,2.]]))
        starts=[np.r_[rho,np.log([sd,c,eps])] for rho,sd,c,eps in
                [(1,1,1,.3),(0,.5,2,.5),(-1,1,.5,.1),(2,2,1,.2)]]
        p,diag=optimize(fun,starts,bounds)
        rho=p[0]
        sd,c,eps=np.exp(p[1:])
        diag.update(rho=rho,sigma_delta=sd,c_length=c,sigma_eps=eps)
        offset=fun(p,True)
        pred_start=perf_counter()
        mean=rho*b["trend"][ids]+offset
        cov=rho**2*b["cov"][joint]+sd**2*matern(b["radii"][joint]/c)
        noise=eps**2
    elif method == LV:
        z=b["z"]
        trend=b["trend"][ix]
        block=b["products"][:,:,ix,:][:,:,:,ix]
        prior=b["prior"][train]
        noise=b["noise"]
        def fun(p):
            delta=p-z
            h=np.exp(-(delta**2).sum(1))
            dh=-2*h[:,None]*delta
            wh=np.einsum("j,ijab->iab",h,block)
            obj,L,a,_=likelihood(prior-np.einsum("i,iab->ab",h,wh)+noise*eye,
                                  y-b["mu"]-trend@h)
            g=sensitivity(L,a)
            return obj,(-trend.T@a-2*np.einsum("ab,iab->i",g,wh))@dh
        center=z.mean(0)
        rng=np.random.default_rng(20261125)
        starts=[*z,center]
        starts.extend(np.clip(center+rng.normal(size=(8-len(starts),2))*1.1,-5,5))
        p,diag=optimize(fun,starts,[(-5,5)]*2)
        diag.update(latent_1=p[0],latent_2=p[1])
        pred_start=perf_counter()
        h=np.exp(-((p-z)**2).sum(1))
        block=b["products"][:,:,ids,:][:,:,:,ids]
        cov=b["prior"][joint]-np.einsum("i,j,ijab->ab",h,h,block)
        mean=b["mu"]+b["trend"][ids]@h
    else:
        v,prior=b["reduction"][train],b["prior"][train]
        m=b["trend"][ix]
        noise=b["noise"]
        def fun(t):
            return likelihood(prior-t*t*v+noise*eye,y-b["mu"]-t*m)[0]
        grid=np.linspace(-b["limit"],b["limit"],41)
        values=np.array([fun(t) for t in grid])
        candidates=list(zip(values,grid))
        extrema=[i for i in range(1,40) if values[i]<=min(values[i-1],values[i+1])]
        brackets=extrema+[int(values.argmin())]
        fits=[minimize_scalar(fun,bounds=(grid[max(0,i-1)],grid[min(40,i+1)]),
                              method="bounded",options={"xatol":1e-9}) for i in set(brackets)]
        obj,t=min(candidates+[(f.fun,f.x) for f in fits])
        diag=dict(lambda_target=t,lambda_limit=b["limit"],converged=all(f.success for f in fits),
                  objective=obj,starts=41)
        pred_start=perf_counter()
        cov=b["prior"][joint]-t*t*b["reduction"][joint]
        mean=b["mu"]+t*b["trend"][ids]
    mean,sd=predict_conditional(y,mean,cov,noise,n)
    diag.update(ms=1000*(perf_counter()-start),predict_ms=1000*(perf_counter()-pred_start))
    return mean,sd,diag


def tree_fit(x,y,w,rng):
    draw=rng.choice(len(y),size=len(y),replace=True,p=w)
    model=DecisionTreeRegressor(max_depth=4,min_samples_leaf=2,random_state=int(rng.integers(2**31-1)))
    model.fit(x[draw],y[draw],check_input=False)
    return model.tree_


def ensemble(x,y,w,n,rng,q,inference=None):
    w=w.copy()
    target_mass=w[n:].sum()
    weights,trees=[],[]
    for _ in range(20):
        tree=tree_fit(x,y,w,rng)
        error=abs(y-tree.predict(x).ravel())
        error/=max(error.max(),1e-30)
        e=w@error
        if e<=1e-15 or (e>=.5 and not trees):
            trees,weights=[tree],[1.]
            break
        if e>=.5:
            break
        beta=e/(1-e)
        trees.append(tree)
        weights.append(-np.log(beta))
        w[n:]*=beta**(1-error[n:])
        w[n:]*=target_mass/w[n:].sum()
    start=perf_counter()
    pred=np.asarray([tree.predict(q).ravel() for tree in trees])
    order=np.argsort(pred,axis=0)
    cumulative=np.asarray(weights)[order].cumsum(0)
    loc=(cumulative>=sum(weights)/2).argmax(0)
    result=pred[order[loc,np.arange(len(q))],np.arange(len(q))]
    if inference is not None:
        inference.append(1000*(perf_counter()-start))
    return result


def boost_path(xs,ys,xt,yt,q,seed,step=None,inference=None):
    rng=np.random.default_rng(seed)
    x=np.vstack([xs,xt]).astype("float32",copy=False)
    y=np.r_[ys,yt]
    n=len(ys)
    w=np.full(len(y),1/len(y))
    initial=len(yt)/len(y)
    predictions=[]
    for s in range(10 if step is None else step+1):
        if step is None or step==s:
            predictions.append(ensemble(x,y,w,n,rng,q,inference))
        if s==9 or s==step:
            break
        if s==8:
            w[:n]=0.
            w[n:]=1/len(yt)
            continue
        err=abs(y-tree_fit(x,y,w,rng).predict(x).ravel())[:n]
        if err.max()>0:
            err/=err.max()
        mass=initial+(1-initial)*(s+1)/9
        goal=w[n:].sum()*(1/mass-1)
        # At beta=0 a perfectly fitted source point retains its weight. Use
        # that limiting distribution if the requested mass falls below it.
        floor=w[:n]@(err==0.)
        if goal<=floor or err.max()==0:
            w[:n]*=(err==0.)
        else:
            logbeta=brentq(lambda v: w[:n]@np.exp(v*err)-goal,
                           -max(750.,750./err[err>0].min()),0.)
            w[:n]*=np.exp(logbeta*err)
        w[:n]*=(1-mass)/w[:n].sum()
        w[n:]=mass/len(yt)
    return np.array(predictions)


def tradaboost(xs,ys,xt,yt,q,seed):
    start=perf_counter()
    xt=xt.astype("float32")
    losses=np.zeros(10)
    for fold,valid in enumerate(np.array_split(np.arange(len(yt)),5)):
        keep=np.ones(len(yt),bool)
        keep[valid]=False
        val=boost_path(xs,ys,xt[keep],yt[keep],xt[valid],seed+fold)
        losses+=((val-yt[valid])**2).sum(1)
    step=int(losses.argmin())
    pred_start=perf_counter()
    # Fit only the CV-selected step on all calibration rows.
    inference=[]
    pred=boost_path(xs,ys,xt,yt,q.astype("float32"),seed+5,step,inference)[0]
    return pred,np.full(len(q),np.nan),dict(cv_step=step+1,cv_mse=losses[step]/len(yt),predict_ms=inference[0],
            ms=1000*(perf_counter()-start),final_fit_predict_ms=1000*(perf_counter()-pred_start))
