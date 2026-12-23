"""report/paper.md -> report/paper.docx. Supports headings, bullets, bold, code, pipe tables, images with captions."""
import re, sys; from docx import Document; from docx.shared import Pt, Inches, RGBColor; from docx.enum.text import WD_ALIGN_PARAGRAPH; from docx.oxml.ns import qn; from docx.oxml import OxmlElement
D = Document(); s = D.sections[0]; s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
st = D.styles; st['Normal'].font.name = 'Times New Roman'; st['Normal'].element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman'); st['Normal'].font.size = Pt(11); st['Normal'].paragraph_format.space_after = Pt(6); st['Normal'].paragraph_format.line_spacing = 1.15
for n, z in (('Title', 17), ('Heading 1', 14), ('Heading 2', 12)):
    f = st[n].font; f.name = 'Times New Roman'; f.size = Pt(z); f.bold = True; f.color.rgb = RGBColor(0, 0, 0); st[n].element.rPr.rFonts.set(qn('w:asciiTheme'), 'Times New Roman') if False else None
    rf = st[n].element.rPr.rFonts; [rf.attrib.pop(qn('w:'+a), None) for a in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme')]; rf.set(qn('w:ascii'), 'Times New Roman'); rf.set(qn('w:hAnsi'), 'Times New Roman')
def runs(p, t, size=None):
    for x in re.split(r'(\*\*.+?\*\*|`.+?`|\*[^*]+?\*)', t):
        if not x: continue
        r = p.add_run(x.strip('*`') if x[0] in '*`' else x); r.bold = x.startswith('**'); r.italic = x[0] == '*' and not x.startswith('**')
        if x[0] == '`': r.font.name = 'Consolas'
        if size: r.font.size = Pt(size)
def edge(cell, **k):
    b = OxmlElement('w:tcBorders')
    for e, v in k.items(): q = OxmlElement('w:'+e); q.set(qn('w:val'), 'single'); q.set(qn('w:sz'), str(v)); b.append(q)
    cell._tc.get_or_add_tcPr().append(b)
SRC, OUT = (sys.argv+['report/paper.md', 'report/paper.docx'])[1:3] if len(sys.argv) > 2 else ('report/paper.md', 'report/paper.docx')
L = open(SRC, encoding='utf8').read().split('\n'); i = 0
while i < len(L):
    t = L[i].rstrip()
    if t.startswith('# '): p = D.add_paragraph(t[2:], style='Title'); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; [e.getparent().remove(e) for e in st['Title'].element.iter(qn('w:pBdr'))] if st['Title'].element.find('.//'+qn('w:pBdr')) is not None else None
    elif t.startswith('## '): D.add_heading(t[3:], 1)
    elif t.startswith('### '): D.add_heading(t[4:], 2)
    elif t.startswith('- '): runs(D.add_paragraph(style='List Bullet'), t[2:])
    elif re.match(r'!\[', t):
        c, f = re.match(r'!\[(.*)\]\((.*)\)', t).groups(); p = D.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True; p.add_run().add_picture('report/'+f, width=Inches(6.4)); runs(D.add_paragraph(), c, 9.5)
    elif t.startswith('|'):
        R = []
        while i < len(L) and L[i].startswith('|'): R.append([c.strip() for c in L[i].strip()[1:-1].split('|')]); i += 1
        R = [r for r in R if not all(re.fullmatch(r':?-+:?', c) for c in r)]; T = D.add_table(len(R), len(R[0])); T.alignment = 1; T.autofit = False
        assert len({len(r) for r in R}) == 1, 'ragged table'
        num = [b > 0 and all(re.match(r'^[-<>]?[\d.]+(,\d+)?%?( to [-\d.]+| \(.*\))?$', r[b]) for r in R[1:]) for b in range(len(R[0]))]
        fx = lambda c, b: c.replace('m-LiNGAM', 'm\u2011LiNGAM') if not (num[b] or '→' in c) else re.sub(r'(?<![\d\w])-(?=[\d.])', '\u2212', c).replace(' ', '\u00a0').replace('\u00a0(', ' (')      # keep numbers, intervals and edges on one line
        R = [R[0]]+[[fx(c, b) for b, c in enumerate(r)] for r in R[1:]]; R[0] = [c.replace('m-LiNGAM', 'm\u2011LiNGAM') for c in R[0]]
        W = lambda w, k=1.: k*sum(.094 if c.isupper() else .115 if c == '→' else .075 if c == '\u2212' else .063 for c in w)      # inches at 9 pt
        mn = [max([W(w) for r in R[1:] for w in r[b].split(' ')]+[W(w, 1.08) for w in R[0][b].split(' ')]+[.25])+.16 for b in range(len(R[0]))]; want = [min(max(len(r[b]) for r in R), 40)*.066+.16 for b in range(len(R[0]))]
        ex = [max(w-m, 0) for w, m in zip(want, mn)]; room = 6.5-sum(mn); assert room > -.01, (R[0], round(room, 2)); f = min(room/max(sum(ex), 1e-9), 1); wd = [m+e*f for m, e in zip(mn, ex)]; wd = [w+(6.5-sum(wd))/len(wd) for w in wd]
        for b, x in enumerate(wd): T.columns[b].width = Inches(x)
        for a, r in enumerate(R):
            tr = T.rows[a]._tr.get_or_add_trPr(); cs = OxmlElement('w:cantSplit'); tr.append(cs)
            if a == 0: h = OxmlElement('w:tblHeader'); tr.append(h)
            for b, c in enumerate(r):
                q = T.cell(a, b); q.width = Inches(wd[b]); p = q.paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1; p.paragraph_format.keep_with_next = a < len(R)-1; runs(p, f'**{c}**' if a == 0 and c else c or '\u00a0', 9)
                if num[b]: p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if a == 0: edge(q, top=8, bottom=4)
                if a == len(R)-1: edge(q, bottom=8)
        D.add_paragraph().paragraph_format.space_after = Pt(2); continue
    elif t: p = D.add_paragraph(); runs(p, t, 9.5 if t.startswith('**Table') else None); p.paragraph_format.keep_with_next = t.startswith('**Table')
    i += 1
if '--journal' in sys.argv:      # page numbers and continuous line numbers for reviewers
    f = s.footer.paragraphs[0]; f.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for k, v in (('begin', None), (None, 'PAGE'), ('end', None)):
        r = f.add_run(); e = OxmlElement('w:fldChar' if k else 'w:instrText'); e.set(qn('w:fldCharType'), k) if k else setattr(e, 'text', v); r._r.append(e)
    n = OxmlElement('w:lnNumType'); n.set(qn('w:countBy'), '5'); n.set(qn('w:restart'), 'continuous'); s._sectPr.find(qn('w:pgMar')).addnext(n)
D.save(OUT); print('saved', OUT)
