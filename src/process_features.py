"""Physical feature map and GP helpers used by the released benchmark."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

P_W = 5.3333
W0_UM = 4.0
MATERIALS = ("AlSiC", "SiC", "ZrO2")
BUDGETS = (5, 10, 15, 20)
SEED = 20261111

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["depth_um"] = out["depth_um"].astype(float)
    out["q_pass_J_cm2"] = 1e5 * P_W / (out["v_mm_s"] * out["h_um"])
    out["dx_um"] = out["v_mm_s"] / out["f_kHz"]
    out["xi"] = out["dx_um"] / W0_UM
    out["eta"] = out["h_um"] / W0_UM
    return out


def coordinates(df: pd.DataFrame) -> np.ndarray:
    dx = df.v_mm_s.to_numpy(float) / df.f_kHz.to_numpy(float)
    xi = dx / W0_UM
    eta = df.h_um.to_numpy(float) / W0_UM
    return np.column_stack([
        np.log(xi / eta),
        -np.log(xi * eta),
        np.log(np.maximum(df.N.to_numpy(float), 1.0)),
        np.log(np.maximum(df.tau_fs.to_numpy(float), 1.0) / 1000.0),
    ])


def direct_features(frame, refs=None):
    result = np.column_stack([coordinates(frame),
                              np.log((frame.q_pass_J_cm2 * frame.N).to_numpy(float))])
    if refs is not None:
        material = np.array([refs[m] for m in frame.material])
        result = np.column_stack([result, material])
    return result


class MaterialMatern(Matern):
    """ARD process coordinates and one shared length for two material axes."""

    def __call__(self, X, Y=None, eval_gradient=False):
        lengths = np.asarray(self.length_scale)
        expanded = np.r_[lengths[:-1], lengths[-1], lengths[-1]]
        kernel = Matern(expanded, self.length_scale_bounds, self.nu)
        if not eval_gradient:
            return kernel(X, Y)
        value, gradient = kernel(X, Y, eval_gradient=True)
        return value, np.concatenate(
            [gradient[..., :-2], gradient[..., -2:].sum(axis=-1, keepdims=True)],
            axis=-1,
        )


@dataclass
class GPState:
    gp: GaussianProcessRegressor
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float

    def predict(self, x):
        mean, sd = self.gp.predict((x - self.x_mean) / self.x_scale, return_std=True)
        return mean * self.y_scale + self.y_mean, sd * self.y_scale

    def condition(self, x, y):
        gp = GaussianProcessRegressor(kernel=clone(self.gp.kernel_), optimizer=None,
                                      normalize_y=False, alpha=1e-8)
        gp.fit(np.vstack([self.gp.X_train_, (x - self.x_mean) / self.x_scale]),
               np.r_[self.gp.y_train_, (y - self.y_mean) / self.y_scale])
        return GPState(gp, self.x_mean, self.x_scale, self.y_mean, self.y_scale)


def fit_gp(x, y, residual=False, material_axes=False):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0.0] = 1.0
    y_mean = 0.0 if residual else float(np.mean(y))
    y_scale = 1.0 if residual else max(float(np.std(y)), 1e-8)
    dim = x.shape[1] - int(material_axes)
    matern_class = MaterialMatern if material_axes else Matern
    amplitude_bound = 0.25 if residual else 100.0
    kernel = (ConstantKernel(0.25 if residual else 1.0, (1e-4, amplitude_bound))
              * matern_class(np.ones(dim), (0.1, 10.0), nu=1.5)
              + WhiteKernel(0.25 if residual else 0.1, (1e-4, 100.0)))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=False,
                                  n_restarts_optimizer=0 if residual else 3,
                                  random_state=SEED)
    gp.fit((x - mean) / scale, (y - y_mean) / y_scale)
    return GPState(gp, mean, scale, y_mean, y_scale)


def target_distribution(state, features, keep=None):
    """Latent cross-covariances and noisy observation variances at target points."""
    gp = state.gp
    if keep is not None:
        gp = GaussianProcessRegressor(kernel=clone(gp.kernel_), optimizer=None, alpha=gp.alpha)
        if keep.any():
            gp.fit(state.gp.X_train_[keep], state.gp.y_train_[keep])
    x = (features - state.x_mean) / state.x_scale
    mean, cov = gp.predict(x, return_cov=True)
    return state.y_mean + state.y_scale * mean, state.y_scale**2 * cov
