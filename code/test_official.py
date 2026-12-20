"""Checks for code/official.py: the compatibility patch, and behaviour on complete data."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official as O, numpy as np, lingam, simulate as S, warnings; from sklearn.linear_model import LogisticRegression; warnings.filterwarnings('ignore')
rng = np.random.default_rng(0); X = rng.standard_normal((800, 5)); y = rng.random(800) < 1/(1+np.exp(-(X[:, 0]-X[:, 2])))
co, Cs, _ = O.LU._logistic_regression_path(X, y, classes=np.unique(y), l1_ratio=1., solver='saga', fit_intercept=True, max_iter=1000, Cs=50); d = []
for i in (8, 15, 25, 40): m = LogisticRegression(C=Cs[i], l1_ratio=1., solver='saga', max_iter=5000, tol=1e-6).fit(X, y); d.append(np.abs(m.coef_[0]-co[i][:-1]).max())
print('patched path vs public scikit-learn class, max coefficient difference', np.round(d, 4), 'zeros at strong penalty', int((co[8][:-1] == 0).sum()))
from joblib import Parallel, delayed; import test_official_cmp as C
R = np.array(Parallel(14)(delayed(C.cmp)(k) for k in range(600))); print('fast ordering vs package: same order', int(R[:, 0].sum()), 'same coefficients', int(R[:, 1].sum()), 'of', len(R)); same = par = 0; e = []
for r in range(20):
    B, D, Y, _ = S.make(1500, 'MNAR', .3, np.random.default_rng([8, r])); a = O.ML.mLiNGAM().fit(D); b = lingam.DirectLiNGAM().fit(D); same += a.causal_order_ == [int(v) for v in b.causal_order_]; e.append(np.mean((a.adjacency_matrix_ != 0) == (b.adjacency_matrix_ != 0)))
print('complete data: mLiNGAM and DirectLiNGAM give the same causal order in', same, 'of 20; edge agreement', round(np.mean(e), 3))
B, D, Y, _ = S.make(500, 'MNAR', .3, np.random.default_rng(5)); a = O.confidence(Y, 'MLINGAM', [1, 2], 5)[0]; b = O.confidence(Y, 'MLINGAM', [1, 2], 5)[0]; print('reproducible', np.array_equal(a, b))
import pandas as pd; o = pd.read_pickle('results/edges_500_100x100.pkl'); o = o[(o.mech == 'MNAR') & (o.rate == .3) & (o.rep == 7) & (o.method == 'LD')]; n = O.main_one(500, 'MNAR', .3, 7, 1); n = n[n.method == 'LD']; print('same dataset as the main study', np.array_equal(o.y.values, n.y.values) and np.isclose(o.cc.iloc[0], n.cc.iloc[0]))
