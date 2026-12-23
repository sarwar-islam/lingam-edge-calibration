"""Checks of audit_sim: nested data, missing rates, ablation end points equal the two complete implementations."""
import audit_sim as A, official as O, core, numpy as np, lingam.missingness_lingam as ML
for m in 'ABCD':
    q = [A.make('BASE', 5000, m, .3, r) for r in range(20)]; M = [np.isnan(y[2]) for y in q]
    d = [abs(np.corrcoef(a[:, i], y[1][:, i])[0, 1]) for a, y in zip(M, q) for i in np.where(a.any(0))[0]]; print(m, 'rate', np.mean([a.mean()*2 for a in M]).round(3), 'complete rows', np.mean([~a.any(1) for a in M]).round(3), 'mean |corr(missing, own value)|', np.mean(d).round(2))
a, b = A.make('BASE', 500, 'A', .3, 1), A.make('BASE', 5000, 'D', .3, 1); print('same graph and nested rows', np.array_equal(a[0], b[0]), np.array_equal(a[1], b[1][:500]))
e1 = e2 = e3 = 0
for r in range(12):
    B, X, Y, U, perm = A.make('BASE', 800, 'A', .3, r); m = ML.mLiNGAM().fit(Y); g = A.Given().setk(m.causal_order_).fit(Y); e1 += np.allclose(m.adjacency_matrix_, g.adjacency_matrix_)
    C = Y[~np.isnan(Y).any(1)]; w = core.est_weights(Y); e2 += np.array_equal(A.fit_t(C, w, core.order(C, w/w.sum())), core.select(core.fit(C, w))[0].astype(float)); e3 += np.allclose(np.tril(B[np.ix_(perm, perm)], -1), B[np.ix_(perm, perm)])
print('supplied order = package', e1, '/12; W.T = our implementation', e2, '/12; true order valid', e3, '/12')
