"""Render diagrams and measured oracle curves as SVG and vector PDF.

Standard library only; run from any directory. Each workflow panel is also
exported separately. All plotted measurements come from measured.json.
"""
from pathlib import Path
from html import escape
import json
import math

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
INK, MUTED, GRID = '#202C38', '#526170', '#E3E8ED'
BLUE, GREEN, RED = '#2867A5', '#287454', '#B34A36'


def rgb(color):
    return ' '.join(f'{int(color[i:i+2], 16)/255:.4f}' for i in (1, 3, 5))


def font_widths(upper, lower):
    result = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', upper))
    result.update(zip('abcdefghijklmnopqrstuvwxyz', lower))
    result.update({c: 556 for c in '0123456789'})
    result.update(dict(zip(' .,:;-/()|=+', [278,278,278,278,278,333,278,333,333,260,584,584])))
    return result


# Standard Helvetica AFM widths keep PDF text aligned with SVG labels.
REGULAR = font_widths(
    [667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611],
    [556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,278,556,500,722,500,500,500])
BOLD = font_widths(
    [722,722,722,722,667,611,778,722,278,556,722,611,833,722,778,667,778,722,667,611,722,667,944,667,667,611],
    [556,611,556,611,556,333,611,611,278,278,556,278,889,611,611,611,611,389,556,333,611,556,778,556,556,500])


class Canvas:
    """Shared primitives for matching SVG and vector PDF exports."""
    def __init__(self, width, height, title):
        self.width, self.height, self.title = width, height, title
        self.svg, self.pdf = [], []

    def text(self, x, y, text, size=16, color=INK, bold=False, anchor='start', rotate=False):
        transform = f" transform='rotate(-90 {x} {y})'" if rotate else ''
        self.svg.append(f"<text x='{x}' y='{y}' font-size='{size}' fill='{color}' font-weight='{700 if bold else 400}' text-anchor='{anchor}'{transform}>{escape(text)}</text>")
        widths = BOLD if bold else REGULAR
        width = sum(widths.get(c, 556) for c in text) * size / 1000
        shift = width/2 if anchor == 'middle' else width if anchor == 'end' else 0
        px, py = x, self.height-y
        matrix = f'0 1 -1 0 {px:.3f} {py-shift:.3f}' if rotate else f'1 0 0 1 {px-shift:.3f} {py:.3f}'
        literal = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        font = 'F2' if bold else 'F1'
        self.pdf.append(f'BT /{font} {size} Tf {rgb(color)} rg {matrix} Tm ({literal}) Tj ET')

    def path(self, points, color=MUTED, width=1.5, dashed=False):
        if not points:
            return
        d = 'M' + ' L'.join(f'{x:.3f} {y:.3f}' for x,y in points)
        dash_svg = " stroke-dasharray='6 4'" if dashed else ''
        self.svg.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{width}'{dash_svg}/>")
        coords = ' '.join(f"{x:.3f} {self.height-y:.3f} {'m' if i == 0 else 'l'}" for i,(x,y) in enumerate(points))
        dash_pdf = '[6 4]' if dashed else '[]'
        self.pdf.append(f'q {rgb(color)} RG {width} w {dash_pdf} 0 d {coords} S Q')

    def rect(self, x, y, w, h, fill, stroke=None, dashed=False):
        dash_svg = " stroke-dasharray='6 4'" if dashed else ''
        dash_pdf = '[6 4]' if dashed else '[]'
        self.svg.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' fill='{fill}' stroke='{stroke or fill}' stroke-width='1.5'{dash_svg}/>")
        self.pdf.append(f'q {rgb(fill)} rg {rgb(stroke or fill)} RG 1.5 w {dash_pdf} 0 d {x} {self.height-y-h} {w} {h} re B Q')

    def dot(self, x, y, color, radius=2.5):
        self.svg.append(f"<circle cx='{x}' cy='{y}' r='{radius}' fill='{color}'/>")
        # Four cubic Bezier arcs draw a circular marker in PDF.
        k, py, r = radius*.55228475, self.height-y, radius
        self.pdf.append(f'q {rgb(color)} rg {x+r} {py} m {x+r} {py+k} {x+k} {py+r} {x} {py+r} c {x-k} {py+r} {x-r} {py+k} {x-r} {py} c {x-r} {py-k} {x-k} {py-r} {x} {py-r} c {x+k} {py-r} {x+r} {py-k} {x+r} {py} c f Q')

    def arrow(self, x1, x2, y):
        self.path([(x1,y),(x2,y)], width=1.8)
        self.path([(x2-6,y-4),(x2,y),(x2-6,y+4)], width=1.8)

    def save(self, name):
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.width}' height='{self.height}' viewBox='0 0 {self.width} {self.height}' font-family='Helvetica, Arial, sans-serif'><title>{escape(self.title)}</title><rect width='100%' height='100%' fill='white'/>" + ''.join(self.svg) + '</svg>')
        (OUT / f'{name}.svg').write_text(svg)
        stream = '\n'.join(self.pdf).encode('ascii')
        objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
                   b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                   f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>'.encode(),
                   b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
                   b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
                   f'<< /Length {len(stream)} >>\nstream\n'.encode()+stream+b'\nendstream']
        data, offsets = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'), [0]
        for i,obj in enumerate(objects, 1):
            offsets.append(len(data))
            data.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
        start = len(data)
        data.extend(f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode())
        for offset in offsets[1:]:
            data.extend(f'{offset:010d} 00000 n \n'.encode())
        data.extend(f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'.encode())
        (OUT / f'{name}.pdf').write_bytes(data)


LANES = [
    ('(a) Reference data', 'Known equations generate the reference trajectories.', [
        ('True physics', ['S1 spring / S2 pendulum', 'S3 equations available'], True),
        ('Generate trajectories', ['DOP853, tolerance 1e-12', 'Reject energy error > 1e-8'], True),
        ('Check and store', ['Fixed splits for S1 and S2', 'Stored step size: 0.05'], True)]),
    ('(b) Training', 'Inputs: training and validation data, model, K, noise and step size.', [
        ('Learned model', ['B1 or learned field', 'Shared models planned'], False),
        ('One-step map', ['Direct B1 or integrator', 'RK4 / leapfrog guards'], True),
        ('K-step trainer', ['Short training windows', '10 seeds per setting'], False),
        ('Checkpoints', ['Save at fixed intervals', 'Parameters and scaling'], False)]),
    ('(c) Evaluation and analysis', 'Inputs: B0 oracle or a frozen checkpoint, plus held-out reference data.', [
        ('Free rollout', ['Feed predictions back', '1,000 steps'], True),
        ('Measure errors', ['VPT and true-energy drift', 'One-step MSE and bias b'], False),
        ('Compare runs', ['Matched settings', 'Bootstrap over seeds'], False),
        ('Test H1-H5', ['Correlations and selection', 'Report supported findings'], False)])]


def draw_lane(c, index, top):
    title, subtitle, boxes = LANES[index]
    c.text(16, top+20, title, 19, bold=True)
    c.text(16, top+43, subtitle, 15, color=MUTED)
    y, gap, count = top+58, 28, len(boxes)
    width = (788-gap*(count-1))/count
    for i,(name,lines,done) in enumerate(boxes):
        x = 16+i*(width+gap)
        c.rect(x,y,width,82,'#ECF5EF' if done else '#FFFFFF',GREEN if done else '#83909C',not done)
        c.text(x+width/2,y+24,name,17,bold=True,anchor='middle')
        for j,text in enumerate(lines):
            c.text(x+width/2,y+47+j*20,text,14,color=MUTED,anchor='middle')
        if i<count-1:
            c.arrow(x+width+4,x+width+gap-4,y+41)


def design():
    c = Canvas(820,492,'Project workflow in three parts')
    for i,name in enumerate(('design_data','design_training','design_evaluation')):
        draw_lane(c,i,i*154)
        separate = Canvas(820,150,LANES[i][0])
        draw_lane(separate,i,0)
        separate.save(name)
    c.rect(16,475,18,12,'#ECF5EF',GREEN)
    c.text(42,486,'In shared code',14)
    c.rect(185,475,18,12,'#FFFFFF','#83909C',True)
    c.text(211,486,'Planned in shared code; separate B1 prototype exists',14)
    c.save('design')


def panel(c,x,title,xr,yr,xt,yt,x_label,y_label,log_x=False):
    y,width,height = 48,350,220
    fx = math.log10 if log_x else lambda v:v
    px = lambda v:x+(fx(v)-fx(xr[0]))/(fx(xr[1])-fx(xr[0]))*width
    py = lambda v:y+height-(math.log10(v)-yr[0])/(yr[1]-yr[0])*height
    c.text(x,23,title,18,bold=True)
    for exponent in yt:
        yy = py(10.0**exponent)
        c.path([(x,yy),(x+width,yy)],GRID,.8)
        c.text(x-10,yy+5,f'1e{exponent}',15,MUTED,anchor='end')
    for value in xt:
        xx = px(value)
        c.path([(xx,y+height),(xx,y+height+5)],MUTED,1)
        c.text(xx,y+height+23,f'{value:g}',15,MUTED,anchor='middle')
    c.path([(x,y),(x,y+height),(x+width,y+height)],MUTED,1)
    c.text(x+width/2,y+height+48,x_label,17,anchor='middle')
    c.text(x-58,y+height/2,y_label,16,anchor='middle',rotate=True)
    return px,py


def oracle(measured):
    c = Canvas(940,370,'Oracle energy drift along rollouts and across step sizes')
    px,py = panel(c,90,'(a) S1 rollout, step size 0.1',(0,1000),(-9,5),
                  (0,250,500,750,1000),(-8,-6,-4,-2,0,2,4),'Rollout step','Median energy drift')
    colors = {'euler':RED,'rk4':BLUE,'leapfrog':GREEN}
    names = {'euler':'Euler','rk4':'RK4','leapfrog':'Leapfrog'}
    for method,color in colors.items():
        values = measured['curves'][f's1|{method}|0.1']
        c.path([(px(i*5),py(v)) for i,v in enumerate(values) if i and v>0],color,2)
    qx,qy = panel(c,565,'(b) Maximum drift in 1,000 steps',(.05,.4),(-7,0),
                  (.05,.1,.2,.4),(-7,-6,-5,-4,-3,-2,-1,0),'Step size (log scale)','Median maximum drift',True)
    for method in ('rk4','leapfrog'):
        for system in ('s1','s2'):
            pts = [(qx(h),qy(measured['oracle'][f'{system}|{method}|{h}']['median_max'])) for h in (.05,.1,.15,.2,.25,.3,.35,.4)]
            c.path(pts,colors[method],2,system=='s2')
            for xx,yy in pts:
                c.dot(xx,yy,colors[method])
    for i,method in enumerate(colors):
        x = 90+i*116
        c.path([(x,350),(x+25,350)],colors[method],2.5)
        c.text(x+32,355,names[method],16)
    c.path([(565,350),(595,350)],MUTED,2)
    c.text(602,355,'S1',16)
    c.path([(660,350),(690,350)],MUTED,2,True)
    c.text(697,355,'S2',16)
    c.save('oracle')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    design()
    oracle(json.loads((ROOT/'measured.json').read_text()))
