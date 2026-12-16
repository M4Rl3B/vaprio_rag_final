"""Generovanie tematických listov a príloh z rovnakých údajov ako Streamlit."""
import json
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from core import DATA, PDF_DIR, load_ontology

sources = {
    'CDC': ('CDC, About E-Cigarettes', 'https://www.cdc.gov/tobacco/e-cigarettes/about.html'),
    'ZDRAVIE': ('CDC, Health Effects of Vaping', 'https://www.cdc.gov/tobacco/e-cigarettes/health-effects.html'),
    'FDA': ('FDA, Electronic Nicotine Delivery Systems', 'https://www.fda.gov/tobacco-products/tobacco-products-ingredients-components/e-cigarettes-vapes-and-other-electronic-nicotine-delivery-systems-ends'),
    'FDA2': ('FDA, Accidental Exposure to E-Liquids', 'https://www.fda.gov/consumers/consumer-updates/how-properly-store-e-liquids-and-prevent-accidental-exposure-e-liquids-children'),
    'DÁTA': ('Vaprio, školský katalóg RDF a CSV', ''),
}
for key, label, slug in [('PRÚD','20.1 Current','20-1-current'),('VÝKON','20.4 Power','20-4-electric-power-and-energy')]:
    sources[key] = ('OpenStax, College Physics 2e, '+label, 'https://openstax.org/books/college-physics-2e/pages/'+slug)
for key, label, code in [('KNÔT','Kapilarita knôtu','8121843'),('SOĽ','Nikotínové soli','7291795'),
                         ('CIEVKA','Teplota žhaviča','5908153'),('ZLOŽENIE','Analýza PG, VG a nikotínu','10254802')]:
    sources[key] = (label+' (PMC'+code+')','https://pmc.ncbi.nlm.nih.gov/articles/PMC'+code+'/')

def line(pdf, y, text, size=11, bold=False, color='#24394B'):
    style = ParagraphStyle('p', fontName='Bold' if bold else 'Regular', fontSize=size,
                           leading=size*1.36, textColor=color)
    item = Paragraph(escape(text), style)
    y -= item.wrap(502,800)[1]
    item.drawOn(pdf,46,y)
    return y

def heading(pdf, slug, title):
    pdf.setFillColorRGB(.04,.18,.27)
    pdf.rect(0,746,596,96,fill=True,stroke=False)
    line(pdf,823,'ELEKTRONICKÉ CIGARETY     /     '+slug[:2]+'     /     '+('KATALÓG' if pdf.getPageNumber()>1 else 'TECHNICKÝ PREHĽAD'),9,True,'#88E1CC')
    y = line(pdf,800,title,17 if len(title)<54 else 14,True,'#FFFFFF')
    assert y>746
    line(pdf,39,'Vaprio     /     Školský projekt      •      14. 12. 2026',9)
    pdf.setFont('Bold',10)
    pdf.drawRightString(548,27,str(pdf.getPageNumber()))
    return 721

def build():
    for name,file in [('Regular','arial'),('Bold','arialbd')]:
        pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file+'.ttf'))
    products = load_ontology()[1]
    topics, mapping = [], {}
    for row in (DATA/'temy.txt').read_text(encoding='utf8').splitlines():
        if row[:2].isdigit():
            slug,title,refs,terms=row.split('|')
            topics.append(dict(file='Info_'+slug+'.pdf',title=title,terms=terms.split(','),
                               sources=[sources[k] for k in refs.split(',')],sections=[]))
        else:
            topics[-1]['sections'].append(row.split('|'))
    PDF_DIR.mkdir(exist_ok=True)
    for t in topics:
        name=t['file']
        slug=name[5:7]
        mapping[name]={}
        pdf=Canvas(str(PDF_DIR/name),pagesize=A4,invariant=1)
        pdf.setTitle(t['title'])
        y=heading(pdf,slug,t['title'])
        for title,body in t['sections']:
            y=line(pdf,y,title,13,True,'#006958')
            y=line(pdf,y-5,body,11.5)-20
        assert y>120,(slug,y)
        line(pdf,118,'ZDROJE     /     Odkazy sa otvoria kliknutím na názov',9,True,'#006958')
        for i,(label,url) in enumerate(t['sources']):
            y=99-15*i
            line(pdf,y,label,9,False,'#205A87')
            if url: pdf.linkURL(url,(45,y-13,545,y+2),relative=0)
        pdf.showPage()
        for p in products:
            if slug != ('11' if p['id'].startswith(('PDF_','EXT_')) else '10'):
                continue
            mapping[name][str(pdf.getPageNumber())]=p['id']
            y=heading(pdf,slug,p['name'])
            y=line(pdf,y,p['id'],11,True,'#006958')-10
            y=line(pdf,y,'Triedy   /   '+', '.join(p['types']),10)-10
            for key,vals in sorted(p['properties'].items()):
                if key!='nazov_produktu':
                    y=line(pdf,y,key.replace('_',' ')+'   /   '+'; '.join(vals),10)-6
            for rel in p['relations']:
                y=line(pdf,y,rel['vztah'].replace('_',' ')+'   /   '+rel['ciel'],10)-6
            assert y>70,(p['name'],y)
            line(pdf,59,'Odvodená príloha z RDF a katalógu. Ceny zodpovedajú dátumu záznamu.',9)
            pdf.showPage()
        pdf.save()
    for name,content in [('pdf_catalog_map',mapping),('information_topics',[{k:v for k,v in t.items() if k!='sections'} | {'headings':[h for h,_ in t['sections']]} for t in topics])]:
        (DATA/(name+'.json')).write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    build()
