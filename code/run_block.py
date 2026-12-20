"""Resumable version of one n-block: same seeds as simulate.py, one checkpoint per mechanism x rate."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulate as S, pandas as pd
from joblib import Parallel, delayed
if __name__ == '__main__':
    n, reps, nb = int(sys.argv[1]), 100, 100; os.makedirs('results/parts', exist_ok=True); parts = []
    with Parallel(14) as P:
        for m in S.MECH:
            for r in (.15, .30):
                f = f'results/parts/{n}_{m}_{int(r*100)}.pkl'; parts.append(f); t = time.time()
                if not os.path.exists(f):
                    pd.concat(P(delayed(S.one)(n, m, r, k, nb) for k in range(reps))).to_pickle(f+'.tmp'); os.replace(f+'.tmp', f)
                print(f, round(time.time()-t), 's', flush=True)
    pd.concat([pd.read_pickle(f) for f in parts]).to_pickle(f'results/edges_{n}_{reps}x{nb}.pkl'); print('done')
