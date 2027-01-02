"""Build a Word copy of summary.md, for reading and commenting in Word or Google Docs.

pandoc converts; this sets the page, the styles and the table layout, and sizes the figures.

  python docs/framing/summary/build_docx.py out.docx
"""
import re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve()
TMP = Path(tempfile.mkdtemp())
PAGE_W, PAGE_H, MARGIN = 11906, 16838, 1247            # A4, in twentieths of a point
TEXT_W = PAGE_W - 2 * MARGIN
# figure widths, % of the text width; the rest are full width
WIDTH = {'zones': 82, 'geometry_swap': 82, 'geometry_size': 78, 'nonlinear_fields': 72}

md = (HERE / 'summary.md').read_text()
md = re.sub(r'^(!\[.*\]\(figures/(\w+)\.jpg\))$',
            lambda m: f'{m[1]}{{width={WIDTH.get(m[2], 100)}%}}', md, flags=re.M)
md = md.replace('\n---\n', '\n')

# table column widths, from the longest cell in each column
tables, cur = [], None
for ln in md.split('\n') + ['']:
    if ln.startswith('|'):
        cur = [] if cur is None else cur
        if not re.fullmatch(r'[\s|:-]+', ln):
            cur.append([c.strip() for c in ln.strip().strip('|').split('|')])
    elif cur is not None:
        tables.append(cur); cur = None
widths = []
for rows in tables:
    w = [min(max(max(len(r[j]) for r in rows), 9), 60) for j in range(len(rows[0]))]
    cols = [TEXT_W * x // sum(w) for x in w]
    cols[-1] = TEXT_W - sum(cols[:-1]); widths.append(cols)
(TMP / 'in.md').write_text(md)

# styles
ref = TMP / 'ref'; ref.mkdir()
subprocess.run(['pandoc', '-o', str(TMP / 'r.docx'), '--print-default-data-file', 'reference.docx'], check=True)
zipfile.ZipFile(TMP / 'r.docx').extractall(ref)
st = (ref / 'word/styles.xml').read_text()
FONT = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri" />'
st = re.sub(r'(<w:rPrDefault>\s*<w:rPr>)\s*<w:rFonts[^>]*/>\s*<w:sz w:val="24" />\s*<w:szCs w:val="24" />',
            r'\1' + FONT + '<w:sz w:val="22" /><w:szCs w:val="22" />', st)
st = st.replace('w:val="en-US" w:eastAsia', 'w:val="en-GB" w:eastAsia')


def restyle(sid, ppr, rpr=''):
    global st
    m = re.search(r'(<w:style [^>]*w:styleId="%s"[^>]*>)(.*?)(</w:style>)' % sid, st, re.S)
    body = re.sub(r'<w:(pPr|rPr)>.*?</w:\1>', '', m[2], flags=re.S)
    st = st[:m.start()] + m[1] + body + f'<w:pPr>{ppr}</w:pPr>' + (f'<w:rPr>{rpr}</w:rPr>' if rpr else '') + m[3] + st[m.end():]


def head(sid, size, before, after, lvl=None):
    o = '' if lvl is None else f'<w:outlineLvl w:val="{lvl}" />'
    restyle(sid, f'<w:keepNext /><w:keepLines /><w:spacing w:before="{before}" w:after="{after}" />{o}',
            f'{FONT}<w:b /><w:color w:val="1F3864" /><w:sz w:val="{size}" /><w:szCs w:val="{size}" />')


head('Title', 44, 0, 120); head('Heading1', 32, 400, 120, 0)
head('Heading2', 26, 300, 100, 1); head('Heading3', 23, 220, 80, 2)
restyle('BodyText', '<w:spacing w:before="0" w:after="140" w:line="269" w:lineRule="auto" />')
restyle('Compact', '<w:spacing w:before="20" w:after="60" w:line="259" w:lineRule="auto" />')
restyle('BlockText', '<w:pBdr><w:left w:val="single" w:sz="12" w:space="10" w:color="8EA9C8" /></w:pBdr>'
        '<w:spacing w:before="60" w:after="140" /><w:ind w:left="400" w:right="400" />', '<w:color w:val="333333" />')
restyle('ImageCaption', '<w:spacing w:before="40" w:after="220" />', '<w:i /><w:color w:val="555555" /><w:sz w:val="19" /><w:szCs w:val="19" />')
restyle('CaptionedFigure', '<w:keepNext /><w:spacing w:before="120" w:after="40" /><w:jc w:val="center" />')
st = re.sub(r'/>\s*(?:&gt;|>)(\s*</w:rPr>)', r'/>\1', st)                       # stray '>' in a default style
st = re.sub(r'(<w:jc [^>]*/>)(\s*)(<w:spacing [^>]*/>)', r'\3\2\1', st)
st = re.sub(r'(<w:vAlign [^>]*/>)(\s*)(<w:tcBorders>.*?</w:tcBorders>)', r'\3\2\1', st, flags=re.S)
(ref / 'word/styles.xml').write_text(st)
subprocess.run(['zip', '-qXr', str(TMP / 'ref.docx'), '.'], cwd=ref, check=True)

subprocess.run(['pandoc', str(TMP / 'in.md'), '-f', 'markdown-subscript-superscript', '-t', 'docx',
                '--shift-heading-level-by=0', '--resource-path', str(HERE),
                '--reference-doc', str(TMP / 'ref.docx'), '-o', str(TMP / 'raw.docx')], check=True)

# tables, page size, and small schema fixes to pandoc's output
work = TMP / 'work'; zipfile.ZipFile(TMP / 'raw.docx').extractall(work)
doc = (work / 'word/document.xml').read_text()
# the document's one title line is the first heading
doc = doc.replace('<w:pStyle w:val="Heading1" />', '<w:pStyle w:val="Title" />', 1)
edge = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="B7C3D0" />'
               for s in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))


def table(m, cols=iter(widths)):
    w, t = next(cols), m[0]
    t = re.sub(r'<w:tblPr>.*?</w:tblPr>', f'<w:tblPr><w:tblStyle w:val="Table" /><w:tblW w:type="dxa" w:w="{TEXT_W}" />'
               f'<w:tblBorders>{edge}</w:tblBorders><w:tblLayout w:type="fixed" /></w:tblPr>', t, count=1, flags=re.S)
    t = re.sub(r'<w:tblGrid>.*?</w:tblGrid>', '<w:tblGrid>' + ''.join(f'<w:gridCol w:w="{c}" />' for c in w) + '</w:tblGrid>', t, count=1, flags=re.S)

    def row(r):
        h, it = 'tblHeader' in r[0], iter(w)
        x = re.sub(r'<w:tcPr\s*/>|<w:tcPr>.*?</w:tcPr>', lambda _: f'<w:tcPr><w:tcW w:w="{next(it)}" w:type="dxa" />'
                   + ('<w:shd w:val="clear" w:color="auto" w:fill="E9EEF4" />' if h else '') + '</w:tcPr>', r[0], flags=re.S)
        return x.replace('<w:r><w:t ', '<w:r><w:rPr><w:b /></w:rPr><w:t ') if h else x
    t = re.sub(r'<w:tr>.*?</w:tr>', row, t, flags=re.S)
    last = t.rfind('<w:tr>')                                    # keep the table on one page
    t = t[:last].replace('<w:pStyle w:val="Compact" />', '<w:pStyle w:val="Compact" /><w:keepNext />') + t[last:]
    return t + '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="160" w:lineRule="exact" /></w:pPr></w:p>'


doc = re.sub(r'<w:tbl>.*?</w:tbl>', table, doc, flags=re.S)
doc = re.sub(r'<w:sectPr\s*/>|<w:sectPr>.*?</w:sectPr>', f'<w:sectPr><w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}" /><w:pgMar w:top="1247" '
             f'w:right="{MARGIN}" w:bottom="1247" w:left="{MARGIN}" w:header="708" w:footer="708" w:gutter="0" /></w:sectPr>', doc, flags=re.S)
doc = re.sub(r'<w:pPr>(<w:numPr>.*?</w:numPr>)(<w:pStyle [^>]*/>)', r'<w:pPr>\2\1', doc, flags=re.S)
(work / 'word/document.xml').write_text(doc)
ct = work / '[Content_Types].xml'; c = ct.read_text()
if 'Extension="jpg"' not in c:
    c = c.replace('<Default ', '<Default Extension="jpg" ContentType="image/jpeg" /><Default ', 1)
ct.write_text(c)
num = work / 'word/numbering.xml'
num.write_text(re.sub(r'(<w:nsid w:val=")([0-9A-Fa-f]+)(")', lambda m: m[1] + m[2].zfill(8) + m[3], num.read_text()))
from lxml import etree                                                          # noqa: E402
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
ORDER = ['embedSystemFonts', 'proofState', 'stylePaneFormatFilter', 'doNotTrackMoves', 'defaultTabStop',
         'drawingGridHorizontalSpacing', 'drawingGridVerticalSpacing', 'displayHorizontalDrawingGridEvery',
         'displayVerticalDrawingGridEvery', 'characterSpacingControl', 'savePreviewPicture', 'footnotePr', 'endnotePr',
         'compat', 'rsids', 'mathPr', 'themeFontLang', 'clrSchemeMapping', 'shapeDefaults', 'decimalSymbol', 'listSeparator']
sett = etree.parse(str(work / 'word/settings.xml')); root = sett.getroot()
kids = [k for k in root if k.tag.startswith(W) and k.tag != W + 'zoom']
for k in list(root): root.remove(k)
for k in sorted(kids, key=lambda k: ORDER.index(k.tag[len(W):]) if k.tag[len(W):] in ORDER else 50): root.append(k)
sett.write(str(work / 'word/settings.xml'), xml_declaration=True, encoding='UTF-8', standalone=True)
OUT.unlink(missing_ok=True)
subprocess.run(['zip', '-qXrD', str(OUT), '[Content_Types].xml', '.'], cwd=work, check=True)
shutil.rmtree(TMP); print('wrote', OUT, OUT.stat().st_size // 1024, 'KB')
