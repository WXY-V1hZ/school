import subprocess
from copy import deepcopy
from docx import Document
from docx.shared import Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
ref='../exp7/report.docx'
src=Path('report.md').read_text().split('\n',1)
subprocess.run(['pandoc','--reference-doc='+ref,'--no-highlight','--shift-heading-level-by=-1','-o','report.docx'],input=src[1],text=True,check=True)
d=Document('report.docx')
old=Document(ref)
table=old.tables[0]
for i in range(2):
    table.cell(i,2).text=''
body=d._element.body
body.insert(0,deepcopy(table._tbl))
title=d.add_paragraph(src[0][2:],'Title')
body.insert(1,title._p)
def tag(parent,name,**attrs):
    el=OxmlElement('w:'+name)
    for a,v in attrs.items():el.set(qn('w:'+a),v)
    parent.append(el)
    return el
for t in d.tables[1:]:
    t.style='Normal Table'
    borders=tag(t._tbl.tblPr,'tblBorders')
    for edge in ['top','bottom','insideH','insideV','left','right']:
        tag(borders,edge,val='single' if edge in ['top','bottom'] else 'nil',sz='12',color='000000')
    for i,row in enumerate(t.rows):
        if not i:tag(row._tr.get_or_add_trPr(),'tblHeader')
        for cell in row.cells:
            if not i:tag(tag(cell._tc.get_or_add_tcPr(),'tcBorders'),'bottom',val='single',sz='6',color='000000')
            for p in cell.paragraphs:
                p.alignment=1
                f=p.paragraph_format
                f.first_line_indent=Pt(0)
                f.keep_with_next=i<len(t.rows)-1
                f.space_before=f.space_after=Pt(3)
                for r in p.runs:r.bold=not i;r.font.size=Pt(10)
results=False
for p in d.paragraphs:
    f=p.paragraph_format
    if p.text=="实验结果与分析":results=True
    if results and p.style.name in ("Body Text","First Paragraph"):f.line_spacing=1.35
    if p.style.name=='Source Code':
        f.line_spacing=Pt(12)
        f.first_line_indent=Pt(0)
        tag(p._p.get_or_add_pPr(),'shd',fill='F3F4F5')
        for r in p.runs:r.font.name='Noto Sans Mono';r.font.size=Pt(8.5)
    if p._p.xpath('.//w:drawing'):
        f.keep_with_next=True
        f.line_spacing=1.
        p.alignment=1
    if p.style.name=='Image Caption':p.alignment=1
for shape in d.inline_shapes:
    shape.height=int(shape.height*Cm(15)/shape.width)
    shape.width=Cm(15)
for r in body.xpath('.//m:r'):
    prop=r.find(qn('w:rPr'))
    if prop is None:
        prop=OxmlElement('w:rPr')
        r.insert(0,prop)
    tag(prop,'rFonts',ascii='Times New Roman',hAnsi='Times New Roman')
d.save('report.docx')
