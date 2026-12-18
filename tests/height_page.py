"""Browser check of the height and biomass page against the running website.  python tests/height_page.py OUT_PREFIX"""
import sys
from playwright.sync_api import sync_playwright
out, U = sys.argv[1], 'http://localhost:8642'
with sync_playwright() as p:
    b = p.chromium.launch(); errs = []
    def page(w, h, **k):
        g = b.new_context(viewport={'width': w, 'height': h}, **k).new_page()
        g.on('pageerror', lambda e: errs.append(str(e))); g.on('console', lambda m: m.type == 'error' and errs.append(m.text))
        g.goto(U); g.wait_for_selector('#load', state='hidden'); g.wait_for_function('VHR!==null'); return g
    g = page(1300, 1150); g.select_option('#layer', 'height'); g.wait_for_timeout(300)
    g.hover('#cv', position={'x': 200, 'y': 200}); g.wait_for_timeout(150); print('hover:', g.inner_text('#read'))
    print('spot:', [l for l in g.inner_text('#verdict').split('\n') if 'tall' in l]); g.screenshot(path=out + '_map.png')
    g.goto(U + '/#biomass'); g.wait_for_timeout(300); print(g.inner_text('#bnow')); g.screenshot(path=out + '_page.png', full_page=True); g.goto(U + '/#explore')
    g.click('#clear'); g.click('#draw')
    for x, y in ((150, 150), (330, 150), (330, 330), (150, 330)): g.click('#cv', position={'x': x, 'y': y}); g.wait_for_timeout(60)
    g.click('#draw'); g.wait_for_timeout(200)
    q = g.evaluate("(()=>{const s=S.spots[0],q=canopyOf(s),m=canopyMap('biomass');let t=0,n=0;for(let j=0;j<NN;j++){const x=F.grid.x0+(j%N+.5)*5,y=F.grid.y0-((j/N|0)+.5)*5;if(inPoly(x,y,s.pts)){t+=m[j];n++}}return [q.biomass.v,t/n,q.area]})()")
    assert abs(q[0] - q[1]) < 1e-6; print('drawn plot matches a direct average', q)
    g.goto(U + '/#biomass'); g.wait_for_timeout(300); n = g.evaluate("[treesIn(S.spots[0]).length, treesIn(S.spots[0]).reduce((a,t)=>a+kgOf(t,'palm',.8),0)/1000]"); txt = g.inner_text('#bnow')
    assert f'{n[0]} trees seen' in txt; print('trees in plot', n, [l for l in txt.split('\n') if 'At least' in l]); g.screenshot(path=out + '_trees.png', full_page=True)
    g.select_option('#tkind', 'other'); g.wait_for_timeout(100); print('as other trees', [l for l in g.inner_text('#bnow').split('\n') if 'At least' in l]); assert g.is_hidden('#tgirthbox')
    g.click('#tshow'); g.wait_for_timeout(400); assert g.evaluate('S.layer') == 'trees'; g.hover('#cv', position={'x': 200, 'y': 200}); g.wait_for_timeout(150); print('tree hover', g.inner_text('#read')); g.screenshot(path=out + '_treemap.png')
    g.click('#view [data-v=over]'); g.wait_for_timeout(200); g.click('#view [data-v=side]')
    g.goto(U + '/#biomass'); g.wait_for_timeout(300); g.click('#rk [data-v=biomass]'); g.fill('#ph', '20.72'); g.fill('#pg', '0.85'); k = g.evaluate('palmKg(20.72,.85)'); assert abs(k - 615.9) < .5, k; print('palms', g.inner_text('#pt')); g.wait_for_timeout(200)
    for v in ('trees', 'learn', 'files', 'explore'): g.goto(U + '/#' + v); g.wait_for_timeout(250)
    for theme in ('light', 'dark'):
        m = page(390, 844, color_scheme=theme); m.goto(U + '/#biomass'); m.wait_for_timeout(400)
        o = m.evaluate('document.documentElement.scrollWidth-innerWidth'); print(theme, 'phone overflow', o); assert o <= 0; m.screenshot(path=f'{out}_phone_{theme}.png', full_page=True)
    print('errors', errs); assert not errs
