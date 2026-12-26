"""Draw the essay's paired diagrams from the engine-checked replay frames."""
from html import escape
import re
from base import coord, idx

# Top-left, side length, key points, free intersections, line segments.
PLATES={
    'timeline/0/1':('C3',10,'E8','E10','E6-E10'),
    'timeline/0/5':('C3',10,'E8 G10','E10','E6-E10 E8-G10'),
    'quality/0/1':('A6',9,'A10 D10 E10','B10 C10','A10-E10'),
    'quality/1/1':('A6',9,'D10 E10 F10','B10 C10 G10 H10','B10-H10'),
    'jointfour/0/1':('A1',11,'F2','B6 G1 G3','G1-B6 F2-J6'),
    'ignore/2/1':('B2',11,'J10','B2 J11 K11','G7-K11 J7-J11 B2-F6'),
    'timeline/2/0':('B1',12,'E6','L5 E10 C8 H3','E2-E10 C8-H3 H9-L5'),
    'timeline/2/2':('B1',12,'E6','K11','E2-E6 G7-K11'),
}


def board(key,lessons):
    name,r,t=key.split('/')
    f=lessons[name]['routes'][int(r)]['frames'][int(t)]
    b=f['board']
    assert len(b)==225
    corner,n,hot,holes,segments=PLATES[key]
    x0,y0=ord(corner[0])-65,int(corner[1:])-1
    size=40*n+40
    def xy(pt):
        y,x=divmod(idx(pt,15),15)
        assert x0<=x<x0+n and y0<=y<y0+n,pt
        return 40*(x-x0+1),40*(y-y0+1)
    svg=[f'<svg viewBox="0 0 {size} {size}" aria-hidden="true">',
         f'<rect width="{size}" height="{size}" rx="10" fill="#f0d3a2"/>']
    for i in range(n):
        a=40*(i+1)
        svg.append(f'<path d="M40 {a}H{n*40} M{a} 40V{n*40}" fill="none" stroke="#956a40" stroke-width="1.2"/>')
        svg.append(f'<text x="{a}" y="18">{chr(65+x0+i)}</text><text x="16" y="{a}">{y0+i+1}</text>')
    for pair in segments.split():
        u,v=pair.split('-')
        x,y=xy(u)
        X,Y=xy(v)
        svg.append(f'<path d="M{x} {y}L{X} {Y}" stroke="#06806b" stroke-width="7" opacity=".78" stroke-linecap="round"/>')
    for i,stone in enumerate(b):
        if stone=='.' or not (x0<=i%15<x0+n and y0<=i//15<y0+n):continue
        x,y=xy(coord(i,15))
        color,edge=('#202421','#0b0f0d') if stone=='b' else ('#fffef7','#ad997a')
        svg.append(f'<circle cx="{x}" cy="{y}" r="17" fill="{color}" stroke="{edge}" stroke-width="1.1"/>')
    for pt in holes.split():
        assert b[idx(pt,15)]=='.',(key,pt)
        x,y=xy(pt)
        svg.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#f0d3a2" stroke="#006450" stroke-width="4"/>')
    for pt in hot.split():
        x,y=xy(pt)
        svg.append(f'<circle cx="{x}" cy="{y}" r="9" fill="#b83a1e" stroke="#fff6dc" stroke-width="2"/>')
    svg.append('</svg>')
    return ''.join(svg)


def illustrate(html,items):
    lessons={item['id']:item for item in items}
    link=r'<a href="#lesson/([a-z0-9]+/\d+/\d+)" class="boardlink">(图[^<]+)</a>'
    def render(match):
        out=['<div class="plate">']
        for key,caption in (match.group(1,2),match.group(3,4)):
            out.append(f'<a class="diagramLink" href="#lesson/{key}" title="打开这一步棋谱">')
            out.append(board(key,lessons))
            out.append('<span>'+escape(caption)+'</span></a>')
        return ''.join(out)+'</div>'
    text,n=re.subn('<p>'+link+' · '+link+'</p>',render,html)
    assert 2*n==len(PLATES)
    return text
