"""순서형 로지스틱(비례오즈) 회귀 — 해석적 gradient를 쓰는 최대우도 추정.
P(Y<=j | x) = sigmoid(theta_j - x'beta), j=1..K-1"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import cohen_kappa_score

class OrdinalLogit:
    def __init__(self, K=8): self.K = K
    def _unpack(self, w, p):
        beta = w[:p]; a = w[p]; d = np.exp(w[p+1:])
        theta = np.concatenate([[a], a + np.cumsum(d)]); return beta, theta
    def _nll(self, w, X, y):
        n, p = X.shape; beta, theta = self._unpack(w, p); eta = X @ beta
        th = np.concatenate([[-np.inf], theta, [np.inf]])
        up, lo = th[y] - eta, th[y-1] - eta
        Fu, Fl = expit(up), expit(lo); pr = np.clip(Fu - Fl, 1e-300, None)
        fu = Fu * (1 - Fu); fl = Fl * (1 - Fl)
        nll = -np.log(pr).sum()
        g_eta = (fu - fl) / pr                      # d(-logp)/d eta
        g_beta = X.T @ g_eta
        g_th = np.zeros(self.K + 1)
        np.add.at(g_th, y, -fu / pr); np.add.at(g_th, y - 1, fl / pr)
        g_th = g_th[1:self.K]                       # theta_1..theta_{K-1}
        J = np.tril(np.ones((self.K-1, self.K-1))); dd = np.concatenate([[1.0], np.exp(w[p+1:])])
        g_w = (J.T @ g_th) * dd                     # chain rule to (a, log d)
        return nll, np.concatenate([g_beta, g_w])
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, int); p = X.shape[1]
        cum = np.cumsum(np.bincount(y, minlength=self.K+1)[1:])[:-1] / len(y)
        th0 = np.log(cum / (1 - cum))
        w0 = np.concatenate([np.zeros(p), [th0[0]], np.log(np.diff(th0))])
        r = minimize(self._nll, w0, args=(X, y), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-6})
        self.beta_, self.theta_ = self._unpack(r.x, p); self.llf_ = -r.fun
        self.converged_ = r.success; self.k_ = p + self.K - 1; self.aic_ = 2*self.k_ - 2*self.llf_
        return self
    def score(self, X): return np.asarray(X, float) @ self.beta_
    def proba(self, X):
        eta = self.score(X); th = np.concatenate([[-np.inf], self.theta_, [np.inf]])
        F = expit(th[None, :] - eta[:, None]); return np.diff(F, axis=1)
    def predict(self, X, rule="argmax", cuts=None):
        if rule == "argmax": return self.proba(X).argmax(1) + 1
        if rule == "expect": return np.clip(np.rint(self.proba(X) @ np.arange(1, self.K+1)), 1, self.K).astype(int)
        if rule == "cuts": return np.digitize(self.score(X), cuts) + 1   # eta가 클수록 높은 등급

def qwk(a, b): return cohen_kappa_score(a, b, weights="quadratic")

def optimize_cuts(model, X, y, K=8, passes=4):
    """학습 데이터에서 잠재점수(eta)의 등급 경계 7개를 QWK가 최대가 되도록 조정.
    시작값: 실제 등급 비율과 같은 분위수. 경계를 하나씩 후보값(잠재점수 0.5% 분위 격자) 위에서 바꿔 보는 좌표 탐색."""
    s = model.score(X)
    grid = np.quantile(s, np.linspace(0.005, 0.995, 199))
    # 시작값 후보 1: 실제 등급 비율 분위수 / 후보 2: 기댓값 규칙과 같은 경계(기댓값이 k+0.5를 넘는 잠재점수)
    c1 = np.quantile(s, np.cumsum(np.bincount(y, minlength=K+1)[1:])[:-1] / len(y))
    ss = np.sort(s)
    th = np.concatenate([[-np.inf], model.theta_, [np.inf]])
    from scipy.special import expit as _e
    E = (np.diff(_e(th[None, :] - ss[:, None]), axis=1) @ np.arange(1, K+1))
    c2 = np.array([ss[min(np.searchsorted(E, k + 0.5), len(ss)-1)] for k in range(1, K)])
    c2 = np.maximum.accumulate(c2 + np.arange(K-1) * 1e-9)
    c = max([c1, c2], key=lambda cc: qwk(y, np.digitize(s, cc) + 1))
    best = qwk(y, np.digitize(s, c) + 1)
    for _ in range(passes):
        for j in range(K - 1):
            lo = c[j-1] if j > 0 else -np.inf; hi = c[j+1] if j < K - 2 else np.inf
            for v in grid[(grid > lo) & (grid < hi)]:
                cc = c.copy(); cc[j] = v; q = qwk(y, np.digitize(s, cc) + 1)
                if q > best: best, c = q, cc
    return c


class PartialOrdinalLogit(OrdinalLogit):
    """부분 비례오즈 모형: Z 열(npo)만 등급 경계마다 다른 계수 gamma_j를 허용.
    P(Y<=j | x, z) = sigmoid(theta_j - x'beta - z'gamma_j)"""
    def fit(self, X, Z, y, init=None):
        """init=(beta, gamma(q), theta): 비례오즈 모형 해에서 출발(권장)"""
        X = np.asarray(X, float); Z = np.asarray(Z, float); y = np.asarray(y, int)
        p, q, K1 = X.shape[1], Z.shape[1], self.K - 1
        def unpack(w):
            beta = w[:p]; G = w[p:p+q*K1].reshape(K1, q); a = w[p+q*K1]; d = np.exp(w[p+q*K1+1:])
            return beta, G, np.concatenate([[a], a + np.cumsum(d)])
        def nll(w):
            beta, G, theta = unpack(w)
            xb = X @ beta; zg = Z @ G.T                                   # n x K1
            eta = np.column_stack([np.zeros(len(y)), xb[:, None] + zg, np.zeros(len(y))])
            th = np.concatenate([[-np.inf], theta, [np.inf]])
            idx = np.arange(len(y))
            up = th[y] - eta[idx, y]; lo = th[y-1] - eta[idx, y-1]
            Fu, Fl = expit(up), expit(lo); raw = Fu - Fl; pr = np.clip(raw, 1e-12, None)
            fu = Fu*(1-Fu); fl = Fl*(1-Fl)
            gb = X.T @ ((fu - fl) / pr)
            gG = np.zeros((K1, q))
            for j in range(1, self.K):                                  # 경계 j의 gamma
                mu_ = (y == j); ml = (y == j + 1)
                gG[j-1] = Z[mu_].T @ (fu[mu_] / pr[mu_]) - Z[ml].T @ (fl[ml] / pr[ml])
            g_th = np.zeros(self.K + 1)
            np.add.at(g_th, y, -fu / pr); np.add.at(g_th, y - 1, fl / pr); g_th = g_th[1:self.K]
            J = np.tril(np.ones((K1, K1))); dd = np.concatenate([[1.0], np.exp(w[p+q*K1+1:])])
            return -np.log(pr).sum(), np.concatenate([gb, gG.ravel(), (J.T @ g_th) * dd])
        cum = np.cumsum(np.bincount(y, minlength=self.K+1)[1:])[:-1] / len(y); th0 = np.log(cum / (1 - cum))
        if init is None:
            w0 = np.concatenate([np.zeros(p + q*K1), [th0[0]], np.log(np.diff(th0))])
        else:
            b0, g0, t0 = init
            w0 = np.concatenate([b0, np.tile(np.asarray(g0, float), K1), [t0[0]], np.log(np.diff(t0))])
        r = minimize(nll, w0, jac=True, method="L-BFGS-B", options={"maxiter": 8000, "gtol": 1e-6})
        self.beta_, self.G_, self.theta_ = unpack(r.x); self.llf_ = -r.fun; self.converged_ = r.success
        self.k_ = p + q*K1 + K1; self.aic_ = 2*self.k_ - 2*self.llf_; self._q = q
        return self
    def cum_proba(self, X, Z):
        eta = (np.asarray(X, float) @ self.beta_)[:, None] + np.asarray(Z, float) @ self.G_.T
        return expit(self.theta_[None, :] - eta)                       # n x K1, P(Y<=j)
    def proba_pp(self, X, Z):
        C = self.cum_proba(X, Z); n = len(C)
        return np.diff(np.column_stack([np.zeros(n), C, np.ones(n)]), axis=1)
