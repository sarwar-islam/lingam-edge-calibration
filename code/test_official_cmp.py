"""Worker for test_official.py."""
def cmp(k):
    import official as O, numpy as np; r = np.random.default_rng([77, k]); n = [70, 200, 500, 1500, 5000][k % 5]; sc = list(O.X2.SC)[k % 4]; B, D, Y = O.X2.make(n, 'MNAR', .3, r, **O.X2.SC[sc]); c = D if k % 2 else O.core.impute(Y, r)
    a, b = O.ML.mLiNGAM().fit(c), O.Fast().fit(c); return [int(v) for v in a.causal_order_] == [int(v) for v in b.causal_order_], np.allclose(a.adjacency_matrix_, b.adjacency_matrix_, atol=1e-8)
