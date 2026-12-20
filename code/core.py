"""DirectLiNGAM and missingness-aware variants, weighted, numpy only."""
import numpy as np
K1, K2, G = 79.047, 7.4129, 0.37457

def _ent(u, w):                       # max-entropy approximation, columns of u, weights sum to 1
    a = np.abs(u); lc = a + np.log1p(np.exp(-2*a)) - np.float32(np.log(2))
    return (1+np.log(2*np.pi))/2 - K1*(w@lc-G)**2 - K2*(w@(u*np.exp(-u*u/2)))**2

def order(X, w):
    """Causal order by the pairwise likelihood-ratio measure; w sums to 1."""
    X = (X - w@X).astype(np.float32); w = w.astype(np.float32)   # single precision: ordering only
    idx = list(range(X.shape[1])); K = []
    while len(idx) > 1:
        Z = X/np.sqrt(w@(X*X)); m = Z.shape[1]
        C = (Z*w[:, None]).T@Z
        I, J = np.triu_indices(m, 1); r = C[I, J]; s = np.sqrt(np.maximum(1-r*r, 1e-12))
        H = _ent(Z, w)
        Hij = _ent((Z[:, I]-r*Z[:, J])/s, w); Hji = _ent((Z[:, J]-r*Z[:, I])/s, w)
        d = (H[J]+Hij)-(H[I]+Hji)     # >0 favours I -> J
        pen = np.zeros(m)
        np.add.at(pen, I, np.minimum(0, d)**2); np.add.at(pen, J, np.minimum(0, -d)**2)
        k = int(np.argmin(pen)); K.append(idx.pop(k))
        x = Z[:, k:k+1]; X = np.delete(Z - x*C[k], k, 1)
    return K + idx

def fit(X, w=None):
    """Return (B, T): coefficient and robust t matrices, entry [i,j] for j -> i."""
    n, p = X.shape; w = np.full(n, 1/n) if w is None else w/w.sum()
    K = order(X, w); X = X - w@X; B = np.zeros((p, p)); T = np.zeros((p, p))
    for q in range(1, p):
        P = K[:q]; i = K[q]; A = X[:, P]; Aw = A*w[:, None]
        M = np.linalg.pinv(Aw.T@A); b = M@(Aw.T@X[:, i]); e = X[:, i]-A@b
        S = Aw*e[:, None]; V = M@(S.T@S)@M
        B[i, P] = b; T[i, P] = b/np.sqrt(np.maximum(np.diag(V), 1e-300))
    return B, T, 1/np.sum(w**2)

def logit(A, y, it=25, ridge=1e-3):
    A = np.c_[np.ones(len(A)), A]; b = np.zeros(A.shape[1]); R = ridge*np.eye(len(b)); R[0, 0] = 0
    for _ in range(it):
        m = 1/(1+np.exp(-np.clip(A@b, -30, 30))); H = (A*(m*(1-m))[:, None]).T@A + R + 1e-9*np.eye(len(b))
        s = np.linalg.solve(H, A.T@(y-m)-R@b); b = b+np.clip(s, -5, 5)
        if np.abs(s).max() < 1e-6: break
    return b, np.sqrt(np.diag(np.linalg.inv(H)))

def est_weights(X, cap=0.99):
    """Inverse P(all observed | X) on complete rows. Logistic model of R_i is fitted on rows where every
    other variable is observed (valid without self-masking or R->R edges), BIC-pruned, then refitted on
    rows where only the kept parents are observed. Weights are truncated at the `cap` quantile."""
    M = np.isnan(X); cc = ~M.any(1); lw = np.zeros(cc.sum()); p = X.shape[1]
    sd = np.nanstd(X, 0); Z = (X-np.nanmean(X, 0))/np.where(sd > 0, sd, 1)
    for i in np.where(M.any(0))[0]:
        o = [j for j in range(p) if j != i]; r = ~M[:, o].any(1); y = M[r, i].astype(float)
        if y.sum() < 5: continue
        b, se = logit(Z[np.ix_(r, o)], y); pa = [o[k] for k in range(p-1) if abs(b[k+1]/se[k+1]) > np.sqrt(np.log(r.sum()))]
        if not pa: continue
        r = ~M[:, pa].any(1); b, _ = logit(Z[np.ix_(r, pa)], M[r, i].astype(float))
        lw += np.logaddexp(0, b[0]+Z[np.ix_(cc, pa)]@b[1:])   # -log P(R_i=0|pa)
    w = np.exp(lw); return np.minimum(w, np.quantile(w, cap))

def impute(X, rng, sweeps=5):
    """One stochastic chained-equation draw: Bayesian linear regression with Gaussian noise."""
    M = np.isnan(X); Y = np.where(M, np.nanmean(X, 0), X); p = X.shape[1]
    cols = np.where(M.any(0))[0]
    for _ in range(sweeps):
        for i in cols:
            o = [j for j in range(p) if j != i]; A = np.c_[np.ones(len(Y)), Y[:, o]]; r = ~M[:, i]
            XtX = np.linalg.inv(A[r].T@A[r]+1e-8*np.eye(p)); b = XtX@(A[r].T@Y[r, i]); df = max(r.sum()-p, 1)
            s2 = np.sum((Y[r, i]-A[r]@b)**2)/rng.chisquare(df)
            b = b+np.linalg.cholesky(s2*XtX)@rng.standard_normal(p)
            Y[M[:, i], i] = A[M[:, i]]@b+np.sqrt(s2)*rng.standard_normal(M[:, i].sum())
    return Y

def select(out):
    B, T, ne = out
    return np.abs(T) > np.sqrt(np.log(max(ne, 3))), np.abs(B) > 0.1

def confidence(X, method, rng, nb=100, full=None, pobs=None):
    """Bootstrap directed-edge frequencies: (BIC rule, |b|>0.1 rule)."""
    n, p = X.shape; a = np.zeros((2, p, p))
    for _ in range(nb):
        ix = rng.integers(0, n, n)
        if method == 'FULL': o = fit(full[ix])
        elif method == 'MI': o = fit(impute(X[ix], rng))
        else:
            D = X[ix]; cc = ~np.isnan(D).any(1)
            if cc.sum() < 3*p: continue
            w = None
            if method == 'MLINGAM': w = est_weights(D)
            if method == 'MLINGAM-O': w = 1/pobs[ix][cc]; w = np.minimum(w, np.quantile(w, .99))
            o = fit(D[cc], w)
        a += np.array(select(o))
    return a/nb
