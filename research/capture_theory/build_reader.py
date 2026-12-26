
"""Embed the verified lessons, exercises and report in an offline HTML reader."""
from base import *
from lessons import course
from figures import illustrate
from drills import drills,advanced
from markdown_it import MarkdownIt
from html import escape
import re

def render(text):
    md=MarkdownIt('commonmark', dict(html=False)).enable('table')
    tokens=md.parse(text)
    seen=set()
    sections={'布局':'opening','中盘':'middle','全局':'value','复盘':'match','十三':'methods'}
    old_number=0
    for i,t in enumerate(tokens):
        if t.type=='heading_open' and t.tag=='h2':
            title=tokens[i+1].content
            key=sections.get(title.split()[0])
            if not key:
                old_number+=1
                key=str(old_number)  # Preserve published links to chapters 1–12.
            assert key not in seen
            seen.add(key)
            t.attrSet('data-key',key)
        if t.type=='inline':
            for el in t.children:
                if el.type!='link_open':continue
                dest=el.attrGet('href')
                if dest.startswith('study.html#'):
                    el.attrSet('href',dest[len('study.html'):])
                    el.attrSet('class','boardlink')
                elif dest.startswith('https://'):
                    el.attrSet('target','_blank')
                    el.attrSet('rel','noopener noreferrer')
    html=md.renderer.render(tokens,md.options,{})
    return html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')

def main():
    packet=dict(**course(),drills=drills()+advanced())
    ids={x['id'] for x in packet['lessons']}
    src=HERE/'reader'
    html=(src/'layout.html').read_text(encoding='utf8')
    js=(src/'app.js').read_text(encoding='utf8')
    report=illustrate(render((HERE/'REPORT.md').read_text(encoding='utf8')),packet['lessons'])
    for section in re.findall(r'href="#lesson/([a-z0-9]+)',html+report):
        assert section in ids,section
    raw=json.dumps(packet,ensure_ascii=False,default=obj,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    tokens={'/* THEME */':(src/'theme.css').read_text(encoding='utf8'),
            '<!-- REPORT -->':report, '/* SCRIPT */':js, '__LESSONS__':raw}
    for key,payload in tokens.items():
        assert html.count(key)==1,key
        html=html.replace(key,payload)
    assert html.count('</script>')==2
    out=HERE/'study.html'
    out.write_text(html,encoding='utf8')
    print(out.name,dict(size=out.stat().st_size,lessons=len(ids),drills=len(packet['drills']),
          routes=sum(len(x['routes']) for x in packet['lessons'])))
if __name__=='__main__':main()
