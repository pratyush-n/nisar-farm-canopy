"""Browser and data check of the explorer website against the running server.

    .venv/bin/python tests/height_page.py OUT_PREFIX
"""
import json
import pathlib
import sys
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
out, U = sys.argv[1], "http://localhost:8642"


def strict_json(text, label):
    def bad(c):
        raise AssertionError(f"Non-standard JSON constant {c!r} in {label}")
    return json.loads(text, parse_constant=bad)


# 1. Verify strict JSON compliance on score files and packed canopy.js
for rel in ("canopy/results/final_scores.json", "canopy/results/wood_scores.json"):
    p = ROOT / rel
    if p.exists():
        strict_json(p.read_text(), rel)
cjs = (ROOT / "explorer/canopy.js").read_text()
assert cjs.startswith("window.CANOPY=") and cjs.endswith(";\n")
strict_json(cjs[len("window.CANOPY="):-2], "explorer/canopy.js")
print("strict JSON checks passed")

with sync_playwright() as p:
    b = p.chromium.launch()
    errs = []

    def page(w, h, **k):
        g = b.new_context(viewport={"width": w, "height": h}, **k).new_page()
        g.on("pageerror", lambda e: errs.append(str(e)))
        g.on("console", lambda m: m.type == "error" and errs.append(m.text))
        g.goto(U)
        g.wait_for_selector("#load", state="hidden")
        g.wait_for_function("VHR!==null")
        return g

    g = page(1300, 1150)
    # Radar default: time/smooth bar is visible
    assert not g.is_hidden("#times")
    g.select_option("#layer", "height")
    g.wait_for_timeout(300)
    # Non-radar layers (height + photo): #times bar should hide cleanly
    assert g.is_hidden("#times"), "#times should be hidden for height + photo"

    # Pane-aware hover: height on left, biomass on right
    g.select_option("#layer2", "biomass")
    g.wait_for_timeout(200)
    g.hover("#cv", position={"x": 200, "y": 200})
    g.wait_for_timeout(150)
    left_read = g.inner_text("#read")
    assert " m" in left_read, left_read
    g.hover("#cv2", position={"x": 200, "y": 200})
    g.wait_for_timeout(150)
    right_read = g.inner_text("#read")
    assert "t/ha" in right_read, right_read
    print("pane hover:", left_read, "|", right_read)

    # Restore photo on right for screenshot & overlay check
    g.select_option("#layer2", "photo")
    g.wait_for_timeout(200)
    g.hover("#cv", position={"x": 200, "y": 200})
    g.wait_for_timeout(150)
    print("hover:", g.inner_text("#read"))
    print("spot:", [l for l in g.inner_text("#verdict").split("\n") if "tall" in l])
    assert "individual tree" in g.inner_text("#verdict")
    g.screenshot(path=out + "_map.png")

    # Overlay fade label must match active layer (not "radar")
    g.click("#view [data-v=over]")
    g.wait_for_timeout(200)
    fadelab = g.inner_text("#fadelab")
    assert "tree height" in fadelab and "radar" not in fadelab, fadelab
    g.screenshot(path=out + "_overlay.png")
    g.click("#view [data-v=side]")
    g.wait_for_timeout(200)

    # Height & biomass page checks
    g.goto(U + "/#biomass")
    g.wait_for_timeout(300)
    btxt = g.inner_text("#biomass")
    assert "Average of a 1 km block" in btxt and "too few" not in btxt
    print(g.inner_text("#bnow"))
    g.screenshot(path=out + "_page.png", full_page=True)

    # Plot drawing + Escape cancel + full polygon plot check
    g.goto(U + "/#explore")
    g.click("#clear")
    g.click("#draw")
    g.click("#cv", position={"x": 150, "y": 150})
    g.keyboard.press("Escape")
    g.wait_for_timeout(100)
    assert g.inner_text("#draw") == "Draw a plot"
    assert g.evaluate("S.spots.length") == 0

    g.click("#draw")
    for x, y in ((150, 150), (330, 150), (330, 330), (150, 330)):
        g.click("#cv", position={"x": x, "y": y})
        g.wait_for_timeout(60)
    g.click("#draw")
    g.wait_for_timeout(200)
    q = g.evaluate("(()=>{const s=S.spots[0],q=canopyOf(s),m=canopyMap('biomass');let t=0,n=0;for(let j=0;j<NN;j++){const x=F.grid.x0+(j%N+.5)*5,y=F.grid.y0-((j/N|0)+.5)*5;if(inPoly(x,y,s.pts)){t+=m[j];n++}}return [q.biomass.v,t/n,q.area]})()")
    assert abs(q[0] - q[1]) < 1e-6
    print("drawn plot matches a direct average", q)

    g.goto(U + "/#biomass")
    g.wait_for_timeout(300)
    n = g.evaluate("[treesIn(S.spots[0]).length, treesIn(S.spots[0]).reduce((a,t)=>a+kgOf(t,'palm',.8),0)/1000, trees().length]")
    txt = g.inner_text("#bnow")
    assert n[2] > 6000, f"expected upgraded tree count > 6000, got {n[2]}"
    assert f"{n[0]} trees seen" in txt or f"{n[0]:,} trees seen" in txt
    assert not g.is_hidden("#tcsv") and not g.is_disabled("#tcsv")
    csv_lines = g.evaluate("plotTreesCsv(S.spots[0]).trim().split('\\n')")
    assert len(csv_lines) == n[0] + 1 and csv_lines[0].startswith("latitude,longitude,")
    print("trees in plot", n[:2], "total in box", n[2], [l for l in txt.split("\n") if "At least" in l])
    g.screenshot(path=out + "_trees.png", full_page=True)

    g.select_option("#tkind", "other")
    g.wait_for_timeout(100)
    print("as other trees", [l for l in g.inner_text("#bnow").split("\n") if "At least" in l])
    assert g.is_hidden("#tgirthbox")
    g.click("#tshow")
    g.wait_for_timeout(400)
    assert g.evaluate("S.layer") == "trees"
    g.hover("#cv", position={"x": 200, "y": 200})
    g.wait_for_timeout(150)
    print("tree hover", g.inner_text("#read"))
    g.screenshot(path=out + "_treemap.png")

    # Palm calculator
    g.goto(U + "/#biomass")
    g.wait_for_timeout(300)
    g.click("#rk [data-v=biomass]")
    g.fill("#ph", "20.72")
    g.fill("#pg", "0.85")
    k = g.evaluate("palmKg(20.72,.85)")
    assert abs(k - 615.9) < 0.5, k
    print("palms", g.inner_text("#pt"))

    # Trees tab: seed, Download CSV enabled, delete & undo
    g.goto(U + "/#trees")
    g.wait_for_timeout(250)
    assert not g.is_hidden("#tdown") and g.is_disabled("#tdown")
    g.click("#seed")
    g.wait_for_timeout(200)
    assert not g.is_disabled("#tdown")
    assert g.evaluate("Trees.list.length") == 2
    g.click("#tlist [data-del]")
    g.wait_for_timeout(150)
    assert g.evaluate("Trees.list.length") == 1 and not g.is_hidden("#tundo")
    g.click("#tundo")
    g.wait_for_timeout(150)
    assert g.evaluate("Trees.list.length") == 2

    # Visit every remaining desktop view and verify zero overflow
    for v in ("learn", "files", "explore"):
        g.goto(U + "/#" + v)
        g.wait_for_timeout(250)
        assert g.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0, f"desktop overflow on {v}"

    # Mobile light & dark checks across views, including bar visibility in #biomass
    for theme in ("light", "dark"):
        m = page(390, 844, color_scheme=theme)
        for v in ("explore", "biomass", "trees", "learn", "files"):
            m.goto(U + "/#" + v)
            m.wait_for_timeout(300)
            o = m.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert o <= 0, f"{theme} phone overflow {o} on {v}"
        m.goto(U + "/#biomass")
        m.wait_for_timeout(300)
        bar_widths = m.evaluate("[...document.querySelectorAll('#biomass .bars .strip b')].map(el => el.getBoundingClientRect().width)")
        assert bar_widths and min(bar_widths) > 40, f"mobile comparison bars too narrow: {bar_widths}"
        print(theme, "phone overflow 0, min bar width", round(min(bar_widths), 1))
        m.screenshot(path=f"{out}_phone_{theme}.png", full_page=True)

    print("errors", errs)
    assert not errs
    b.close()
