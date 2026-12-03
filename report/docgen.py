"""Shared writer for the submission documents: one list of content blocks -> Word (.docx) and PDF.

Blocks: ('title', text), ('sub', text), ('h', level, text), ('p', text), ('ul', [items]),
('table', header, rows, caption), ('img', path, width_cm, caption), ('pagebreak',),
('abstract', text) and ('kw', text) for the paper.
The PDF is printed by headless Chrome from an HTML rendering of the same blocks.
"""
import html
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ACCENT = (0x1f, 0x3b, 0x73)
FONT_FA = Path(__file__).resolve().parent.parent / 'demo' / 'assets' / 'fonts' / 'Vazirmatn-var.woff2'
# inline formulas keep left-to-right order inside Persian text (Unicode isolates)
LTR_TOKENS = ['4_demo_video', '1_technical_report', '2_source_code.zip', '3_documents/fa', '3_documents/en', '0_judges_guide', '(EAR−c)/(b−c)', 'w = n/(n0+n)', 'α = 0.1', 'EAR/b', 'max(0, off − adaptive)', 'k·(1 − w)', 'n/(n0+n)']
_re = None


def ltr(text):
    global _re
    import re
    if _re is None:
        _re = re.compile('|'.join(re.escape(t) for t in sorted(LTR_TOKENS, key=len, reverse=True)))
    return _re.sub(lambda m: '\u2066' + m.group(0) + '\u2069', text)


LABELS = {'en': ('Abstract.', 'Keywords:'), 'fa': ('چکیده.', 'کلیدواژه‌ها:')}


def _rtl_docx(doc, font='Tahoma'):
    """Mark every paragraph, run and table of a Word document as right-to-left (Persian)."""
    def para(p):
        ppr = p._p.get_or_add_pPr()
        if ppr.find(qn('w:bidi')) is None:
            ppr.insert(0, OxmlElement('w:bidi'))
        for r in p.runs:
            rpr = r._r.get_or_add_rPr()
            if rpr.find(qn('w:rtl')) is None:
                rpr.append(OxmlElement('w:rtl'))
            fonts = rpr.find(qn('w:rFonts'))
            if fonts is None:
                fonts = OxmlElement('w:rFonts')
                rpr.insert(0, fonts)
            fonts.set(qn('w:cs'), font)
            if r.font.size is not None:
                sz = OxmlElement('w:szCs')
                sz.set(qn('w:val'), str(int(r.font.size.pt * 2)))
                rpr.append(sz)
    for p in doc.paragraphs:
        para(p)
    for t in doc.tables:
        tpr = t._tbl.tblPr
        if tpr.find(qn('w:bidiVisual')) is None:
            tpr.append(OxmlElement('w:bidiVisual'))
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    para(p)
    for st in ('Normal', 'Heading 1', 'Heading 2', 'Heading 3', 'Title', 'List Bullet'):
        try:
            rpr = doc.styles[st].element.get_or_add_rPr()
            fonts = rpr.find(qn('w:rFonts'))
            if fonts is None:
                fonts = OxmlElement('w:rFonts')
                rpr.insert(0, fonts)
            fonts.set(qn('w:cs'), font)
        except KeyError:
            pass


class Doc:
    def __init__(self, lang='en'):
        self.blocks = []
        self.lang = lang

    def _fix(self):
        if self.lang != 'fa':
            return self.blocks
        out = []
        for b in self.blocks:
            if b[0] in ('p', 'abstract', 'kw', 'sub'):
                b = (b[0], ltr(b[1]))
            elif b[0] == 'ul':
                b = ('ul', [ltr(i) for i in b[1]])
            elif b[0] == 'table':
                b = ('table', b[1], [[ltr(str(v)) for v in r] for r in b[2]], b[3])
            out.append(b)
        return out

    def title(self, t): self.blocks.append(('title', t))
    def sub(self, t): self.blocks.append(('sub', t))
    def h(self, t, level=1): self.blocks.append(('h', level, t))
    def p(self, t): self.blocks.append(('p', t))
    def ul(self, items): self.blocks.append(('ul', list(items)))
    def table(self, head, rows, cap=None): self.blocks.append(('table', head, rows, cap))
    def img(self, path, w, cap): self.blocks.append(('img', str(path), w, cap))
    def pagebreak(self): self.blocks.append(('pagebreak',))
    def abstract(self, t): self.blocks.append(('abstract', t))
    def kw(self, t): self.blocks.append(('kw', t))

    # ------------------------------------------------------------------ Word
    def to_docx(self, path, font='Calibri', size=10.5):
        doc = Document()
        st = doc.styles['Normal']
        st.font.name, st.font.size = font, Pt(size)
        for s in doc.sections:
            s.left_margin = s.right_margin = Cm(2)
            s.top_margin = s.bottom_margin = Cm(1.8)
        for b in self._fix():
            k = b[0]
            if k == 'title':
                doc.add_heading(b[1], 0)
            elif k == 'sub':
                p = doc.add_paragraph(b[1])
                p.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)
            elif k == 'h':
                doc.add_heading(b[2], b[1])
            elif k == 'p':
                doc.add_paragraph(b[1])
            elif k in ('abstract', 'kw'):
                p = doc.add_paragraph()
                r = p.add_run(LABELS[self.lang][0 if k == 'abstract' else 1] + ' ')
                r.bold = True
                r2 = p.add_run(b[1])
                r2.italic = k == 'kw'
            elif k == 'ul':
                for it in b[1]:
                    doc.add_paragraph(it, style='List Bullet')
            elif k == 'table':
                head, rows, cap = b[1], b[2], b[3]
                t = doc.add_table(rows=1, cols=len(head))
                t.style = 'Light Grid Accent 1'
                for i, hh in enumerate(head):
                    t.rows[0].cells[i].text = hh
                for row in rows:
                    cells = t.add_row().cells
                    for i, v in enumerate(row):
                        cells[i].text = str(v)
                for row in t.rows:
                    for c in row.cells:
                        for p in c.paragraphs:
                            for run in p.runs:
                                run.font.size = Pt(8.5)
                if cap:
                    p = doc.add_paragraph(cap)
                    p.runs[0].italic = True
            elif k == 'img':
                if Path(b[1]).exists():
                    doc.add_picture(b[1], width=Cm(b[2]))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p = doc.add_paragraph(b[3])
                    p.runs[0].italic = True
            elif k == 'pagebreak':
                doc.add_page_break()
        if self.lang == 'fa':
            _rtl_docx(doc)
        doc.save(path)

    # ------------------------------------------------------------------ HTML / PDF
    def to_html(self, path, columns=1, serif=False):
        e = html.escape
        font = "'Times New Roman',Times,serif" if serif else 'Calibri,Arial,sans-serif'
        fa = self.lang == 'fa'
        if fa:
            font = "Vazirmatn,Tahoma,sans-serif"
        size = '9.6pt' if columns == 2 else '10.5pt'
        css = [
            f'body{{font-family:{font};font-size:{size};line-height:1.42;color:#1f1f1d;max-width:{"18cm" if columns == 2 else "17.5cm"};margin:auto}}',
            'h1{font-size:13pt;margin:14px 0 5px;color:#1f3b73}h2{font-size:11pt;margin:10px 0 4px;color:#1f3b73}',
            'h3{font-size:10pt;margin:8px 0 3px}',
            '.title{font-size:19pt;font-weight:700;margin-top:0;color:#1f3b73;line-height:1.2}.sub{color:#555;margin:6px 0 12px}',
            'table{border-collapse:collapse;width:100%;font-size:8pt;margin:6px 0}td,th{border:1px solid #c9c8c2;padding:2px 4px;vertical-align:top}',
            'th{background:#e8edf7}.cap{font-style:italic;color:#555;font-size:8.5pt;margin:2px 0 10px}img{display:block;margin:6px auto;max-width:100%}',
            '.abs{border-top:1px solid #999;border-bottom:1px solid #999;padding:6px 0;margin:8px 0;text-align:justify}',
            'p{text-align:justify;margin:5px 0}ul{margin:4px 0;padding-left:18px}li{margin:2px 0}',
            '@page{size:A4;margin:1.6cm}h1,h2,h3{page-break-after:avoid;break-after:avoid}table,img,.cap{page-break-inside:avoid;break-inside:avoid}',
            '.pb{page-break-after:always}',
        ]
        if columns == 2:
            css.append('.cols{column-count:2;column-gap:0.7cm}.cols img{max-width:100%}.wide{column-span:all}')
        if fa:
            css.insert(0, f"@font-face{{font-family:Vazirmatn;src:url('file://{FONT_FA}') format('woff2');font-weight:100 900}}")
            css.append('body{line-height:1.75}ul{padding-left:0;padding-right:18px}p{text-align:justify}'
                       '.ltr{direction:ltr;unicode-bidi:embed}td,th{text-align:right}')
        out = [f'<!doctype html><html lang="{self.lang}" dir="{"rtl" if fa else "ltr"}"><head><meta charset="utf-8"><style>', *css,
               '</style></head><body>']
        opened = False
        for b in self._fix():
            k = b[0]
            if columns == 2 and not opened and k not in ('title', 'sub', 'abstract', 'kw'):
                out.append('<div class="cols">')
                opened = True
            if k == 'title':
                out.append(f'<div class="title">{e(b[1])}</div>')
            elif k == 'sub':
                out.append(f'<div class="sub">{e(b[1])}</div>')
            elif k == 'abstract':
                out.append(f'<div class="abs"><b>{LABELS[self.lang][0]}</b> {e(b[1])}</div>')
            elif k == 'kw':
                out.append(f'<p><b>{LABELS[self.lang][1]}</b> <i>{e(b[1])}</i></p>')
            elif k == 'h':
                out.append(f'<h{b[1]}>{e(b[2])}</h{b[1]}>')
            elif k == 'p':
                out.append(f'<p>{e(b[1])}</p>')
            elif k == 'ul':
                out.append('<ul>' + ''.join(f'<li>{e(i)}</li>' for i in b[1]) + '</ul>')
            elif k == 'table':
                out.append('<table><tr>' + ''.join(f'<th>{e(hh)}</th>' for hh in b[1]) + '</tr>' +
                           ''.join('<tr>' + ''.join(f'<td>{e(str(v))}</td>' for v in row) + '</tr>' for row in b[2]) + '</table>')
                if b[3]:
                    out.append(f'<div class="cap">{e(b[3])}</div>')
            elif k == 'img':
                if Path(b[1]).exists():
                    out.append(f'<img src="file://{Path(b[1]).resolve()}" style="width:{b[2]}cm"><div class="cap">{e(b[3])}</div>')
            elif k == 'pagebreak':
                out.append('<div class="pb"></div>')
        if opened:
            out.append('</div>')
        out.append('</body></html>')
        Path(path).write_text('\n'.join(out))

    def build(self, stem, columns=1, serif=False, docx_font='Calibri'):
        """Write <stem>.docx and <stem>.pdf (HTML kept next to them as <stem>.html)."""
        stem = Path(stem)
        self.to_docx(stem.with_suffix('.docx'), font=docx_font)
        html_path, pdf_path = stem.with_suffix('.html'), stem.with_suffix('.pdf')
        self.to_html(html_path, columns=columns, serif=serif)
        subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', '--no-pdf-header-footer',
                        '--allow-file-access-from-files', f'--print-to-pdf={pdf_path}', f'file://{html_path.resolve()}'],
                       check=False, capture_output=True)
        print('wrote', stem.with_suffix('.docx'), 'and', pdf_path if pdf_path.exists() else '(PDF failed)')
        return stem.with_suffix('.docx'), pdf_path
