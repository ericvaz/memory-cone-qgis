"""Does a hexagon's own history help to predict where a class appears next?"""
import numpy as np

from .cube import last_held, residual_memory, trailing_median

PERSIST = 3                                            # an entry counts when the class holds for three years
STATE_NAMES = ["share", "margin", "ring1", "ring2", "ring3"]


class Predictors:
    """Predictors and events for entry into class k. Everything at year t uses maps up to t only."""

    def __init__(self, share, rings, core, k, exclude=None, max_exclude=0.25, delta=0.2):
        self.share, self.rings, self.k = share, rings, k
        self.T, self.n, self.K = share.shape
        self.raw = share.argmax(2)
        self.trail = trailing_median(share).argmax(2)
        self.core = core.copy()
        if exclude is not None:                        # judged on the first four years, before any forecast
            self.core &= ~(share[:4, :, exclude] > max_exclude).any(0)
        self.is_k = self.raw == k
        self.last = last_held(self.is_k)
        self.memory = residual_memory(share[:, :, k], delta)

    def at_risk(self, t):
        return self.core & ~self.is_k[t] & (self.trail[t] != self.k)

    def events(self, t):
        return self.is_k[t + 1:t + 1 + PERSIST].all(0)

    def state(self, t):
        """Present composition of the hexagon and of rings 1 to 3."""
        s = self.share[t, :, self.k]
        rest = np.delete(self.share[t], self.k, axis=1).max(1)
        return np.column_stack([np.eye(self.K)[self.raw[t]], s, s - rest]
                               + [s[self.rings[d]].mean(1) for d in (1, 2, 3)])

    def history(self, t):
        """The hexagon's own past: recent change, highest share, when the class was last held, residual memory."""
        s = self.share[:, :, self.k]
        held = self.last[t] >= 0
        since = np.where(held, t - self.last[t], t + 1)
        return np.column_stack([s[t] - s[t - 1], s[t] - s[t - 3], s[:t].max(0), held, np.log1p(since),
                                self.memory[t] - s[t]])

    def design(self, t, with_history):
        return np.hstack([self.state(t), self.history(t)]) if with_history else self.state(t)


class Logistic:
    """Logistic regression with an L2 penalty on standardized predictors, fitted by Newton steps."""

    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def fit(self, X, y, extra=None):
        self.mean, self.sd = X.mean(0), X.std(0)
        self.sd = np.where(self.sd > 0, self.sd, 1.0)
        Z = self._matrix(X, extra)
        P = np.eye(Z.shape[1]) * self.penalty
        P[0, 0] = 0.0
        y = y.astype(float)
        beta = np.zeros(Z.shape[1])
        beta[0] = np.log(max(y.mean(), 1e-9) / max(1 - y.mean(), 1e-9))
        value = self._loss(Z, y, beta, P)
        for _ in range(100):
            p = self._sigmoid(Z @ beta)
            grad = Z.T @ (p - y) + P @ beta
            step = np.linalg.lstsq((Z * (p * (1 - p))[:, None]).T @ Z + P, grad, rcond=None)[0]
            scale = 1.0
            while scale > 1e-6:
                new = self._loss(Z, y, beta - scale * step, P)
                if new <= value:
                    break
                scale /= 2
            else:
                break
            beta = beta - scale * step
            done = value - new < 1e-9 * max(1.0, abs(value))
            value = new
            if done:
                break
        self.beta = beta
        return self

    def predict(self, X, extra=None):
        return self._sigmoid(self._matrix(X, extra) @ self.beta)

    def _matrix(self, X, extra):
        parts = [np.ones((X.shape[0], 1)), (X - self.mean) / self.sd]
        return np.hstack(parts + ([extra] if extra is not None else []))

    @staticmethod
    def _sigmoid(v):
        return 1.0 / (1.0 + np.exp(-np.clip(v, -500, 500)))

    @staticmethod
    def _loss(Z, y, beta, P):
        v = Z @ beta
        return float((np.logaddexp(0, v) - y * v).sum() + 0.5 * beta @ P @ beta)


def expected_hits(p, y, n):
    """Events among the n highest scores, with ties at the cut-off shared out."""
    thr = np.sort(p)[::-1][n - 1]
    above, tied = p > thr, p == thr
    return float(y[above].sum() + (n - above.sum()) * y[tied].mean())


def split_years(T, n_test=5):
    """Forecast years for training and testing. No training event is confirmed after the first test year."""
    last = T - 1 - PERSIST
    test = list(range(last - n_test + 1, last + 1))
    train = list(range(3, test[0] - PERSIST + 1))
    return train, test


def evaluate(pred, n_test=5):
    """Figure of merit out of sample, with and without the hexagon's own history."""
    train, test = split_years(pred.T, n_test)
    if len(train) < 1:
        raise ValueError("The series is too short for a held-out test. With {} test years it needs at least {} maps."
                         .format(n_test, n_test + 2 * PERSIST + 3))
    risk = {t: pred.at_risk(t) for t in train + test}
    y_train = np.concatenate([pred.events(t)[risk[t]] for t in train])
    out = dict(train=train, test=test, train_events=int(y_train.sum()),
               test_events=int(sum(pred.events(t)[risk[t]].sum() for t in test)), fom={}, hits={})
    if out["train_events"] < 1 or out["test_events"] < 1:
        raise ValueError("Too few lasting entries into this class ({} for training, {} for testing)."
                         .format(out["train_events"], out["test_events"]))
    at_risk = sum(int(risk[t].sum()) for t in test)
    H = sum(pred.events(t)[risk[t]].sum() ** 2 / max(risk[t].sum(), 1) for t in test)
    out["fom"]["random"] = float(H / (2 * out["test_events"] - H))
    out["at_risk"] = at_risk
    for name, hist in (("present", False), ("history", True)):
        model = Logistic().fit(np.vstack([pred.design(t, hist)[risk[t]] for t in train]), y_train)
        H = 0.0
        for t in test:
            y = pred.events(t)[risk[t]]
            if y.sum():
                H += expected_hits(model.predict(pred.design(t, hist)[risk[t]]), y, int(y.sum()))
        out["hits"][name] = H
        out["fom"][name] = H / (2 * out["test_events"] - H)
    return out


def forecast(pred, with_history=True):
    """Probability of a lasting entry after the last map, for hexagons at risk (NaN elsewhere)."""
    years = range(3, pred.T - PERSIST)
    X, Y = [], []
    for t in years:
        risk = pred.at_risk(t)
        X.append(pred.design(t, with_history)[risk])
        Y.append(pred.events(t)[risk])
    y = np.concatenate(Y)
    if y.sum() < 1:
        raise ValueError("No lasting entry into this class was found, so there is nothing to learn from.")
    model = Logistic().fit(np.vstack(X), y)
    t = pred.T - 1
    risk = pred.at_risk(t)
    p = np.full(pred.n, np.nan)
    p[risk] = model.predict(pred.design(t, with_history)[risk])
    return p, int(y.sum())
