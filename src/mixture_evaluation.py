"""Predictive scores and quantiles for the frozen GP mixture protocol."""

import numpy as np
from scipy.special import erf, logsumexp, ndtr, ndtri

CORE = ["rmse_um", "mae_um", "log_rmse", "r2", "deep_rmse_um", "deep_bias_um", "deep_under_frac",
        "picp_95", "log_nll", "rel_width_95", "picp_95_moment", "log_nll_moment"]
IMSE = "active_delta_imse"

def log_quantiles(w,mu,sd):
    if len(w)==1:
        return mu[0]+ndtri(np.array([.025,.975]))[:,None]*sd[0]
    bounds_low=(mu-6*sd).min(0)
    bounds_high=(mu+6*sd).max(0)
    result=[]
    for p in [.025,.975]:
        low=bounds_low.copy();high=bounds_high.copy()
        while np.max(high-low)>1e-7:
            mid=.5*(low+high)
            left=w@ndtr((mid-mu)/sd)<p
            low=np.where(left,mid,low)
            high=np.where(left,high,mid)
        result.append(.5*(low+high))
    return np.array(result)


def mixture_stats(w,mu,sd,y,noise):
    sd=np.maximum(sd,1e-6)
    mean=w@mu
    obs=np.sqrt(w@(sd**2+(mu-mean)**2))
    latent=np.sqrt(np.maximum(obs**2-noise,0.))
    lo,hi=log_quantiles(w,mu,sd)
    err=(y-mu)/sd
    nll=-logsumexp(-.5*(np.log(2*np.pi)+err**2)-np.log(sd),b=w[:,None],axis=0)
    return dict(mean=mean,obs=obs,latent=latent,low=lo,high=hi,nll=nll)


def mix_quantile(w, mu, sd, q):
    """Exact quantile of Gaussian mixture sum_g w_g N(mu_g, sd_g^2) via vectorized bisection."""
    # w: (G,), mu: (G, N), sd: (G, N)
    lo = np.min(mu - 6.0 * sd, axis=0)
    hi = np.max(mu + 6.0 * sd, axis=0)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        cdf = w @ (0.5 * (1.0 + erf((mid[None, :] - mu) / (np.maximum(sd, 1e-12) * np.sqrt(2.0)))))
        lo = np.where(cdf < q, mid, lo)
        hi = np.where(cdf >= q, mid, hi)
    return 0.5 * (lo + hi)
