"""Patient-similarity (spectral) representation of the clinically residualised molecular block.

Let M (n x p) be the molecular rank profiles after (i) ridge residualisation on the baseline design and (ii) centring and
scaling. The patient-by-patient similarity network is K = M M^T. Its eigen-decomposition K = V diag(ev) V^T gives latent
coordinates U = V sqrt(ev); every non-null direction is retained (the representation is exact, not truncated). New
patients are placed by N M^T V diag(ev)^(-1/2); in the fitted model this is absorbed into a per-gene weight vector.
"""
import numpy as np

from .errors import NumericalError


def residualise(design_with_intercept, molecular, ridge=0.5):
    """Ridge-regress each gene on the baseline design; return (residual matrix, coefficients)."""
    Q = design_with_intercept
    coef = np.linalg.solve(Q.T @ Q + ridge * np.eye(Q.shape[1]), Q.T @ molecular)
    return molecular - Q @ coef, coef


def dense_representation(design_with_intercept, molecular, ridge=0.5):
    """Return dict(U, ev, Bres, mu, scale, M): latent training coordinates, residualisation constants and the scaled residual matrix M."""
    Q = design_with_intercept
    m, rb = residualise(Q, molecular, ridge)
    mu = m.mean(axis=0)
    m = m - mu
    sc = np.sqrt(np.mean(np.sum(m * m, axis=1)))
    if not np.isfinite(sc) or sc <= 0:
        raise NumericalError("the molecular block has no variance after residualisation")
    m = m / sc
    ev, vec = np.linalg.eigh(m @ m.T)
    keep = ev > max(ev.max() * 1e-10, 1e-12)
    root = np.sqrt(ev[keep]); u = vec[:, keep]
    return dict(U=u * root, ev=ev[keep], Bres=rb, mu=mu, scale=sc, M=m)


def consensus_direction(source_gradients, U):
    """Unit vector in latent space: mean over source groups of the normalised, eigenvalue-stabilised gradient direction.

    source_gradients: (S, n) gradient of each source-group loss with respect to the linear predictor at the baseline offset.
    """
    v = source_gradients @ U
    eig = np.sum(U * U, axis=0)
    v = v / np.sqrt(eig + 0.01 * eig.max())[None, :]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    avg = v.mean(axis=0)
    return avg / np.linalg.norm(avg)


def amplify(U, v):
    """Rank-one stretch of the latent coordinates along v with the Frobenius norm preserved. Returns (U', c)."""
    B = U @ v
    c = np.linalg.norm(U) / np.sqrt(np.sum(U * U) + 3 * np.sum(B * B))
    return c * (U + np.outer(B, v)), c


def ridge_scale(ev, alpha=16.0, ridge=0.025):
    """Latent ridge level: `ridge` times the share of eigenvalue mass that survives the saturating weight 1/(1 + alpha ev/ev_max)."""
    return ridge * np.sum(ev / (1 + alpha * ev / ev.max())) / ev.sum()
