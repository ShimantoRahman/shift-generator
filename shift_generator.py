"""
Dataset shift generator based on class-conditional Gaussian copulas.

The generator is fitted on a real binary classification dataset. Each class is modelled separately by a Gaussian
copula, or by a mixture of Gaussian copulas. A copula separates the marginal distribution of every feature from the
dependence between the features, so each can be changed on its own. Three kinds of shift are available:

- label shift: the class prevalence changes, the feature distribution within each class stays the same;
- marginal shift: the quantile functions of selected features are multiplied by a factor;
- covariance shift: the Fisher z-transforms of the correlations between selected features are multiplied by a factor.

Shifts return a new generator, so they can be combined::

    generator = ShiftGenerator.fit(X, y)
    shifted = generator.label_shift(odds_ratio=2).marginal_shift(['income', 'spending'], 0.9)
    X_new, y_new = shifted.sample(10_000, random_state=0)

All features must be numeric and free of missing values; encode categorical features as numbers first.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import QuantileTransformer

#: Features with at most this many distinct values keep their exact observed values.
MAX_DISCRETE_VALUES = 50
_EPS = 1e-9


@dataclass(frozen=True)
class EmpiricalMarginal:
    """Marginal of a discrete feature: samples only the observed values."""

    values: np.ndarray  # sorted observed values
    is_integer: bool

    @classmethod
    def fit(cls, x: np.ndarray) -> EmpiricalMarginal:
        x = np.asarray(x, dtype=float)
        return cls(np.sort(x), bool(np.all(np.mod(x, 1) == 0)))

    def to_uniform(self, x: np.ndarray) -> np.ndarray:
        """Mid-rank pseudo-observations in (0, 1), so that ties do not bias the fitted correlations."""
        lo = np.searchsorted(self.values, x, side='left')
        hi = np.searchsorted(self.values, x, side='right')
        return (lo + hi + 1) / (2 * (len(self.values) + 1))

    def from_uniform(self, u: np.ndarray) -> np.ndarray:
        idx = np.clip((np.asarray(u) * len(self.values)).astype(int), 0, len(self.values) - 1)
        return self.values[idx]

    def scaled(self, factor: float) -> EmpiricalMarginal:
        values = self.values * factor
        if self.is_integer:
            values = np.round(values)
        return EmpiricalMarginal(np.sort(values), self.is_integer)


@dataclass(frozen=True)
class SmoothedMarginal:
    """
    Marginal of a continuous feature: a quantile function interpolated linearly between the observed values.

    Each distinct value sits at its mid-rank probability, and the support extends half a gap beyond the smallest and
    largest value. A scaled marginal therefore moves values smoothly instead of onto a fixed grid of observed values.
    A frequent zero (at least 1% of the observations) stays an exact point mass, which scaling leaves in place.
    Integer-valued features are rounded after sampling.
    """

    knot_values: np.ndarray  # non-decreasing
    knot_probs: np.ndarray  # increasing from 0 to 1
    is_integer: bool = False
    zero_mass: tuple[float, float] | None = None  # probability interval that maps onto exactly 0

    @classmethod
    def fit(cls, x: np.ndarray, min_zero_mass: float = 0.01) -> SmoothedMarginal:
        x = np.asarray(x, dtype=float)
        values, counts = np.unique(x, return_counts=True)
        n = len(x)
        cum = np.cumsum(counts)
        knot_values = list(values)
        knot_probs = list((cum - counts / 2) / n)

        zero_mass = None
        zero = np.flatnonzero(values == 0)
        if len(zero) and counts[zero[0]] / n >= min_zero_mass:
            k = zero[0]
            lo, hi = (cum[k] - counts[k]) / n, cum[k] / n
            knot_values[k : k + 1] = [0.0, 0.0]
            knot_probs[k : k + 1] = [lo, hi]
            zero_mass = (lo, hi)

        # Extend the support by half a gap at both ends (not below zero for a non-negative feature).
        if knot_probs[0] > 0:
            gap = (values[1] - values[0]) / 2 if len(values) > 1 else 0.0
            lower = values[0] - gap
            if values[0] >= 0:
                lower = max(lower, 0.0)
            knot_values.insert(0, lower)
            knot_probs.insert(0, 0.0)
        if knot_probs[-1] < 1:
            gap = (values[-1] - values[-2]) / 2 if len(values) > 1 else 0.0
            knot_values.append(values[-1] + gap)
            knot_probs.append(1.0)

        is_integer = bool(np.all(np.mod(x, 1) == 0))
        return cls(np.asarray(knot_values), np.asarray(knot_probs), is_integer, zero_mass)

    def to_uniform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.zero_mass is None:
            u = np.interp(x, self.knot_values, self.knot_probs)
        else:
            lo, hi = self.zero_mass
            neg, pos = self.knot_values < 0, self.knot_values > 0
            below = np.interp(x, np.r_[self.knot_values[neg], 0.0], np.r_[self.knot_probs[neg], lo])
            above = np.interp(x, np.r_[0.0, self.knot_values[pos]], np.r_[hi, self.knot_probs[pos]])
            u = np.where(x < 0, below, np.where(x > 0, above, (lo + hi) / 2))
        return np.clip(u, _EPS, 1 - _EPS)

    def from_uniform(self, u: np.ndarray) -> np.ndarray:
        values = np.interp(np.asarray(u, dtype=float), self.knot_probs, self.knot_values)
        return np.round(values) if self.is_integer else values

    def scaled(self, factor: float) -> SmoothedMarginal:
        if factor <= 0:
            raise ValueError('Marginal shift factors must be positive.')
        return replace(self, knot_values=self.knot_values * factor)


def fit_marginal(x: np.ndarray) -> EmpiricalMarginal | SmoothedMarginal:
    """Exact empirical marginal for discrete features, smoothed marginal for continuous ones."""
    if len(np.unique(x)) <= MAX_DISCRETE_VALUES:
        return EmpiricalMarginal.fit(x)
    return SmoothedMarginal.fit(x)


def nearest_correlation(A: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Nearest correlation matrix in Frobenius norm (Higham 2002, alternating projections with Dykstra's correction)."""
    Y = (A + A.T) / 2
    dS = np.zeros_like(Y)
    for _ in range(max_iter):
        R = Y - dS
        eigval, eigvec = np.linalg.eigh(R)
        X = (eigvec * np.maximum(eigval, 0)) @ eigvec.T
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        converged = np.linalg.norm(Y_new - Y, 'fro') / np.linalg.norm(Y, 'fro') < tol
        Y = Y_new
        if converged:
            break
    # Guard against tiny negative eigenvalues from round-off, so that the Cholesky factor exists.
    eigval, eigvec = np.linalg.eigh(Y)
    Y = (eigvec * np.maximum(eigval, 1e-8)) @ eigvec.T
    d = np.sqrt(np.diag(Y))
    return Y / np.outer(d, d)


@dataclass(frozen=True)
class GaussianCopula:
    """Marginals per feature plus the correlation matrix of their normal scores."""

    columns: tuple[str, ...]
    marginals: dict
    corr: np.ndarray

    @classmethod
    def fit(cls, X: pd.DataFrame) -> GaussianCopula:
        columns = tuple(X.columns)
        marginals = {c: fit_marginal(X[c].to_numpy(dtype=float)) for c in columns}
        Z = np.column_stack([stats.norm.ppf(marginals[c].to_uniform(X[c].to_numpy(dtype=float))) for c in columns])
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.corrcoef(Z, rowvar=False)
        # A constant feature (possible within a class) has no correlation: treat it as uncorrelated.
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        return cls(columns, marginals, nearest_correlation(corr))

    def sample_from_latent(self, eps: np.ndarray) -> np.ndarray:
        """Map independent standard normal draws of shape (n, d) to feature values."""
        U = stats.norm.cdf(eps @ np.linalg.cholesky(self.corr).T)
        return np.column_stack([self.marginals[c].from_uniform(U[:, i]) for i, c in enumerate(self.columns)])

    def with_scaled_marginals(self, columns: list[str], factor: float) -> GaussianCopula:
        marginals = {c: m.scaled(factor) if c in columns else m for c, m in self.marginals.items()}
        return replace(self, marginals=marginals)

    def with_scaled_correlations(self, columns: list[str], factor: float) -> GaussianCopula:
        """Multiply the Fisher z-transform of every correlation within ``columns`` by ``factor``, then repair."""
        idx = [self.columns.index(c) for c in columns]
        R = self.corr.copy()
        for i in idx:
            for j in idx:
                if i != j:
                    R[i, j] = np.tanh(np.arctanh(np.clip(R[i, j], -0.99999, 0.99999)) * factor)
        return replace(self, corr=nearest_correlation(R))


def _cluster(X: pd.DataFrame, n_components: int, min_size: int, random_state: int) -> np.ndarray:
    """K-means clusters on normal scores; clusters smaller than ``min_size`` are merged into the nearest one."""
    if n_components <= 1 or len(X) < 2 * min_size:
        return np.zeros(len(X), dtype=int)
    Z = QuantileTransformer(output_distribution='normal', n_quantiles=min(1000, len(X))).fit_transform(X)
    km = KMeans(n_components, n_init=4, random_state=random_state).fit(Z)
    labels, centers = km.labels_.copy(), km.cluster_centers_
    while True:
        sizes = np.bincount(labels, minlength=len(centers))
        small = [k for k in range(len(centers)) if 0 < sizes[k] < min_size]
        if not small:
            break
        k = small[0]
        others = [j for j in range(len(centers)) if j != k and sizes[j] > 0]
        target = others[int(np.argmin(np.linalg.norm(centers[others] - centers[k], axis=1)))]
        labels[labels == k] = target
    _, labels = np.unique(labels, return_inverse=True)
    return labels


@dataclass(frozen=True)
class ShiftGenerator:
    """
    Per class, a mixture of Gaussian copulas, plus the probability of the positive class.

    Fit it with :meth:`fit`, shift it with :meth:`label_shift`, :meth:`marginal_shift` and
    :meth:`covariance_shift`, and draw data with :meth:`sample`.
    """

    components: dict  # class -> tuple of GaussianCopula
    weights: dict  # class -> component weights
    prevalence: float  # probability of class 1

    @classmethod
    def fit(cls, X: pd.DataFrame, y, n_components: int = 1, random_state: int = 0) -> ShiftGenerator:
        """
        Fit the generator on numeric features ``X`` and binary labels ``y`` (0/1).

        With ``n_components > 1``, each class is clustered with k-means on the normal scores of its features, and
        every cluster gets its own copula. Clusters with fewer than ``max(30, 2 * n_features)`` rows are merged into
        the nearest cluster.
        """
        X = pd.DataFrame(X).reset_index(drop=True).astype(float)
        y = np.asarray(y).astype(int)
        if X.isna().any().any():
            raise ValueError('X contains missing values; drop or impute them first.')
        if not set(np.unique(y)) <= {0, 1}:
            raise ValueError('y must contain binary labels 0 and 1.')

        min_size = max(30, 2 * X.shape[1])
        components, weights = {}, {}
        for c in (0, 1):
            Xc = X[y == c].reset_index(drop=True)
            labels = _cluster(Xc, n_components, min_size, random_state)
            components[c] = tuple(
                GaussianCopula.fit(Xc[labels == k].reset_index(drop=True)) for k in range(labels.max() + 1)
            )
            weights[c] = np.bincount(labels) / len(labels)
        return cls(components, weights, float(y.mean()))

    @property
    def columns(self) -> list[str]:
        return list(self.components[0][0].columns)

    def sample(self, n: int, random_state=None) -> tuple[pd.DataFrame, np.ndarray]:
        """Draw ``n`` rows: labels first, then a mixture component per row, then the features."""
        rng = np.random.default_rng(random_state)
        y = (rng.uniform(size=n) < self.prevalence).astype(int)
        component = np.zeros(n, dtype=int)
        for c in (0, 1):
            rows = np.flatnonzero(y == c)
            component[rows] = rng.choice(len(self.weights[c]), size=len(rows), p=self.weights[c])
        eps = rng.standard_normal((n, len(self.columns)))

        X = np.empty((n, len(self.columns)))
        for c in (0, 1):
            for k, copula in enumerate(self.components[c]):
                rows = np.flatnonzero((y == c) & (component == k))
                if len(rows):
                    X[rows] = copula.sample_from_latent(eps[rows])
        return pd.DataFrame(X, columns=self.columns), y

    def label_shift(self, odds_ratio: float | None = None, prevalence: float | None = None) -> ShiftGenerator:
        """
        Change the class prevalence; the distribution of the features within each class stays the same.

        Give either ``odds_ratio``, which multiplies the odds of the positive class, or the new ``prevalence``.
        """
        if (odds_ratio is None) == (prevalence is None):
            raise ValueError('Give exactly one of odds_ratio and prevalence.')
        if odds_ratio is not None:
            odds = self.prevalence / (1 - self.prevalence) * odds_ratio
            prevalence = odds / (1 + odds)
        if not 0 < prevalence < 1:
            raise ValueError('The prevalence must lie strictly between 0 and 1.')
        return replace(self, prevalence=float(prevalence))

    def marginal_shift(self, columns: list[str], strength: float, classes=(0, 1)) -> ShiftGenerator:
        """
        Multiply the quantile function of each feature in ``columns`` by ``strength``.

        Location and spread are scaled together (e.g. 1.1 for 10% inflation, 0.9 for a 10% contraction). The
        dependence between the features is unchanged. By default both classes shift; pass ``classes=(1,)`` to shift
        the positive class only.
        """
        return self._shift_copulas(lambda copula: copula.with_scaled_marginals(columns, strength), columns, classes)

    def covariance_shift(self, columns: list[str], strength: float, classes=(0, 1)) -> ShiftGenerator:
        """
        Multiply the Fisher z-transform of every correlation between the features in ``columns`` by ``strength``.

        A strength above 1 strengthens the dependence, below 1 weakens it, and 0 removes it. The marginals are
        unchanged. If the result is not a valid correlation matrix, the nearest one (Higham 2002) is used.
        """
        return self._shift_copulas(lambda copula: copula.with_scaled_correlations(columns, strength), columns, classes)

    def _shift_copulas(self, shift, columns, classes) -> ShiftGenerator:
        unknown = set(columns) - set(self.columns)
        if unknown:
            raise ValueError(f'Unknown columns: {sorted(unknown)}')
        components = {
            c: tuple(shift(copula) for copula in copulas) if c in classes else copulas
            for c, copulas in self.components.items()
        }
        return replace(self, components=components)
