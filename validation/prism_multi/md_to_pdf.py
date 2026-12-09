"""Render a simple Markdown report (headings, paragraphs, bullets, tables, bold, code) to PDF.

  python prism_multi/md_to_pdf.py <report.md> <out.pdf> [figure.png:caption ...]   (from validation/)
Figures given on the command line are appended after the section whose heading contains
'Results'; a line ![caption](path.png) places a figure where it stands.
"""

import html
import re
import sys
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIGS = [a.split(':', 1) for a in sys.argv[3:]]
ttf = Path(matplotlib.get_data_path())/'fonts/ttf'
for name, f in (('DV', 'DejaVuSans.ttf'), ('DVB', 'DejaVuSans-Bold.ttf'),
                ('DVI', 'DejaVuSans-Oblique.ttf'), ('DVBI', 'DejaVuSans-BoldOblique.ttf'),
                ('DVM', 'DejaVuSansMono.ttf')):
    pdfmetrics.registerFont(TTFont(name, str(ttf/f)))
pdfmetrics.registerFontFamily('DV', normal='DV', bold='DVB', italic='DVI', boldItalic='DVBI')
INK, INK2, RULE = colors.HexColor('#1f2328'), colors.HexColor('#57606a'), colors.HexColor('#d0d7de')
body = ParagraphStyle('b', fontName='DV', fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6)
bullet = ParagraphStyle('bl', parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
bullet2 = ParagraphStyle('bl2', parent=bullet, leftIndent=28, bulletIndent=18)
eq = ParagraphStyle('eq', parent=body, leftIndent=18, textColor=INK, spaceAfter=4)
cell = ParagraphStyle('c', parent=body, fontSize=8, leading=10.2, spaceAfter=0)
cellh = ParagraphStyle('ch', parent=cell, fontName='DVB')
h1 = ParagraphStyle('h1', parent=body, fontName='DVB', fontSize=17, leading=21, spaceAfter=6)
h2 = ParagraphStyle('h2', parent=body, fontName='DVB', fontSize=12.5, leading=16, spaceBefore=12,
                    spaceAfter=5, keepWithNext=1)
h3 = ParagraphStyle('h3', parent=body, fontName='DVB', fontSize=10.6, leading=14, spaceBefore=8,
                    spaceAfter=3, keepWithNext=1)
cap = ParagraphStyle('cap', parent=body, fontSize=8.2, leading=11, textColor=INK2, spaceAfter=10)
SUB = {'₊': '+', '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7',
       '₈': '8', '₉': '9'}
SUP = {'⁻': '−', '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7',
       '⁸': '8', '⁹': '9'}


def inline(s):
    """Markdown inline marks to reportlab markup."""
    s = html.escape(s, quote=False)
    s = re.sub(r'`([^`]+)`', r'<font name="DVM" size="8.6">\1</font>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'(?<![\w*])\*([^*]+)\*(?![\w*])', r'<i>\1</i>', s)
    s = re.sub('[' + ''.join(SUB) + ']+', lambda m: '<sub>' + ''.join(SUB[c] for c in m.group())
               + '</sub>', s)
    s = re.sub('[' + ''.join(SUP) + ']+', lambda m: '<super>' + ''.join(SUP[c] for c in m.group())
               + '</super>', s)
    s = re.sub(r'_\{([^}]+)\}', r'<sub>\1</sub>', s)
    s = re.sub(r'\^\{([^}]+)\}', r'<super>\1</super>', s)
    s = re.sub(r'\^([A-Za-z0-9])', r'<super>\1</super>', s)
    return s


def table(rows):
    data = [[Paragraph(inline(c.strip()), cellh if i == 0 else cell) for c in r] for i, r in
            enumerate(rows)]
    ncol = len(rows[0])
    first = 0.30 if ncol > 3 else 0.4
    w = 17.2*cm
    widths = [w*first] + [w*(1 - first)/(ncol - 1)]*(ncol - 1)
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([('LINEBELOW', (0, 0), (-1, 0), 0.8, INK),
                           ('LINEBELOW', (0, 1), (-1, -1), 0.3, RULE),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('TOPPADDING', (0, 0), (-1, -1), 2.5),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]))
    return [t, Spacer(1, 8)]


def figure(path, caption):
    ir = ImageReader(path)
    iw, ih = ir.getSize()
    w = 17.2*cm
    if w*ih/iw > 21.5*cm:                       # tall figures: fit the page with the caption
        w = 21.5*cm*iw/ih
    return [KeepTogether([Image(path, width=w, height=w*ih/iw), Paragraph(inline(caption), cap)])]


story, para, rows = [], [], []
lines = SRC.read_text().splitlines()


def flush():
    global para, rows
    if para:
        story.append(Paragraph(inline(' '.join(para)), body))
        para = []
    if rows:
        story.extend(table(rows))
        rows = []


placed = False
for ln in lines:
    s = ln.rstrip()
    if s.startswith('|'):
        if para:
            flush()
        cells = s.strip('|').split('|')
        if not all(re.fullmatch(r'\s*:?-+:?\s*', c) for c in cells):
            rows.append(cells)
        continue
    if rows:
        flush()
    if not s.strip():
        flush()
        continue
    m_fig = re.match(r'^!\[(.*)\]\((.+)\)\s*$', s)
    if m_fig:                                   # inline figure: ![caption](path)
        flush()
        story.extend(figure(m_fig.group(2), m_fig.group(1)))
    elif s.startswith('### '):
        flush()
        story.append(Paragraph(inline(s[4:]), h3))
    elif s.startswith('## '):
        flush()
        if FIGS and not placed and story and 'Results' not in s and any(
                isinstance(x, Paragraph) and x.style is h2 and 'Results' in x.text for x in story):
            for f, c in FIGS:
                story.extend(figure(f, c))
            placed = True
        story.append(Paragraph(inline(s[3:]), h2))
    elif s.startswith('# '):
        flush()
        story.append(Paragraph(inline(s[2:]), h1))
    elif s.strip() == '---':
        flush()
        story.append(Spacer(1, 6))
    elif re.match(r'^  +- ', s):
        flush()
        story.append(Paragraph(inline(s.strip()[2:]), bullet2, bulletText='–'))
    elif s.startswith('- '):
        flush()
        story.append(Paragraph(inline(s[2:]), bullet, bulletText='•'))
    elif s.startswith('  ') and not para:
        story.append(Paragraph(inline(s.strip()), eq))
    else:
        para.append(s.strip())
flush()
if FIGS and not placed:
    for f, c in FIGS:
        story.extend(figure(f, c))


def page(c, d):
    c.setFont('DV', 7.5)
    c.setFillColor(INK2)
    c.drawRightString(A4[0] - 2*cm, 1.2*cm, f'{d.page}')


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.9*cm, rightMargin=1.9*cm, topMargin=1.8*cm,
                  bottomMargin=1.8*cm, title=SRC.stem.replace('_', ' ')).build(
    story, onFirstPage=page, onLaterPages=page)
print('saved', OUT)
