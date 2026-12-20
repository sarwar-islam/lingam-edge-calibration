import zipfile, re, sys, html
f = sys.argv[1]; z = zipfile.ZipFile(f); print([ (i.filename, i.file_size) for i in z.infolist() if 'sheet' in i.filename or 'workbook.xml' in i.filename])
ss = [html.unescape(''.join(re.findall(r'<t[^>]*>([^<]*)</t>', s))) for s in re.findall(r'<si>(.*?)</si>', z.read('xl/sharedStrings.xml').decode('utf8'), re.S)] if 'xl/sharedStrings.xml' in z.namelist() else []
print(re.findall(r'<sheet [^>]*name="([^"]*)"', z.read('xl/workbook.xml').decode()))
import pandas as pd
def col(r): 
    n = 0
    for c in re.match('[A-Z]+', r).group(): n = n*26+ord(c)-64
    return n-1
def sheet(name):
    rows = []
    for r in re.findall(r'<row [^>]*?(?:/>|>(.*?)</row>)', z.read(name).decode('utf8'), re.S):
        d = {}
        for ref, attrs, body in re.findall(r'<c r="([A-Z]+\d+)"([^>]*?)(?:/>|>(.*?)</c>)', r, re.S):
            v = re.search(r'<v>([^<]*)</v>', body or ''); t = re.search(r'<t[^>]*>([^<]*)</t>', body or '')
            if v: d[col(ref)] = ss[int(v[1])] if 't="s"' in attrs else html.unescape(v[1])
            elif t: d[col(ref)] = html.unescape(t[1])
        rows.append(d)
    return pd.DataFrame(rows).sort_index(axis=1)
if __name__ == '__main__':
    for n in sorted(x for x in z.namelist() if x.startswith('xl/worksheets/sheet')):
        t = sheet(n); print(n, t.shape)
        for c in t.columns:
            v = t[c].iloc[1:]; print(c, '|', str(t[c].iloc[0])[:70], '| missing', int(v.isna().sum()), '| unique', v.nunique(), '|', [str(x)[:18] for x in v.dropna().unique()[:5]])
