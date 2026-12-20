import pandas as pd, glob
for f in glob.glob('data/raw/**/*.csv', recursive=True):
    d = pd.read_csv(f); print(f, d.shape, 'duplicates', d.duplicated().sum())
    print(pd.DataFrame({'type': d.dtypes.astype(str), 'missing': d.isna().sum(), 'unique': d.nunique(), 'example': d.iloc[0].astype(str)}).to_string()); print(d.describe().T.round(3).to_string())
