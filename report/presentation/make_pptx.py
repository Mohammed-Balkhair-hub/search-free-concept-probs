"""Export presentation.html to presentation.pptx.

Each slide is rendered by headless Google Chrome at 1920x1080 (x1.5 for
sharpness) and placed full-bleed on a 16:9 PowerPoint slide, with the speaker
notes from the HTML. The stepped animation slide becomes five build slides
(steps 1-5) joined by fade transitions, so pressing the next key in
PowerPoint plays it step by step, as in the HTML deck.

The slide text is part of the image, so edit presentation.html (via
build_deck.py) and re-run this script; do not edit the .pptx by hand.

Usage: python make_pptx.py   (needs python-pptx and Google Chrome)
"""
import html
import re
import subprocess
import tempfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.util import Emu, Inches

HERE = Path(__file__).parent
DECK = HERE / "presentation.html"
OUT = HERE / "presentation.pptx"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SCALE = 1.5


def parse_slides(src):
    """Per slide: header, title text, steps, and the speaker-note paragraphs."""
    out = []
    for m in re.finditer(r'<section class="slide[^"]*"([^>]*)>(.*?)</section>', src, re.S):
        attrs, body = m.group(1), m.group(2)
        header = re.search(r'data-header="([^"]*)"', attrs)
        steps = re.search(r'data-steps="(\d+)"', attrs)
        title = re.search(r"<h[12][^>]*>(.*?)</h[12]>", body, re.S)
        note = re.search(r'<aside class="notes" hidden>(.*?)</aside>', body, re.S)
        paras = re.findall(r"<p>(.*?)</p>", note.group(1), re.S) if note else []
        clean = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
        out.append(dict(header=header.group(1) if header else "",
                        steps=int(steps.group(1)) if steps else 0,
                        title=clean(title.group(1)) if title else "",
                        paras=[clean(p) for p in paras]))
    return out


def render(url, png):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--window-size=1920,1080", f"--force-device-scale-factor={SCALE}",
                    "--virtual-time-budget=4000", f"--screenshot={png}", url],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def add_fade(slide):
    """<p:transition><p:fade/></p:transition>, placed after clrMapOvr as the schema requires."""
    ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    tr = etree.SubElement(slide._element, f"{{{ns}}}transition", spd="med")
    etree.SubElement(tr, f"{{{ns}}}fade")
    anchor = slide._element.find(f"{{{ns}}}clrMapOvr")
    if anchor is None:
        anchor = slide._element.find(f"{{{ns}}}cSld")
    anchor.addnext(tr)


def main():
    slides = parse_slides(DECK.read_text())
    pres = Presentation()
    pres.slide_width, pres.slide_height = Inches(13.333), Inches(7.5)
    blank = pres.slide_layouts[6]
    with tempfile.TemporaryDirectory() as tmp:
        for i, s in enumerate(slides, 1):
            frames = [(f"{i}.{k}", k) for k in range(1, s["steps"] + 1)] if s["steps"] else [(str(i), 0)]
            for hash_, k in frames:
                png = Path(tmp) / f"s{hash_}.png"
                render(f"file://{DECK}?export#{hash_}", png)
                slide = pres.slides.add_slide(blank)
                pic = slide.shapes.add_picture(str(png), 0, 0, pres.slide_width, pres.slide_height)
                pic._element.nvPicPr.cNvPr.set("descr", s["title"] or "Title slide")
                pic.name = f"Slide {i}" + (f", step {k}" if k else "")
                if k:
                    # each build slide carries its own [step k] line; the first also has the header
                    lines = [p for p in s["paras"] if p.startswith(f"[step {k}]")]
                    note = (s["header"] + "\n" if k == 1 else "") + "\n".join(lines)
                    if k > 1:
                        add_fade(slide)
                else:
                    note = "\n".join(([s["header"]] if s["header"] else []) + s["paras"])
                slide.notes_slide.notes_text_frame.text = note
                print(f"slide {i}" + (f" step {k}" if k else ""), "·", s["title"][:60])
    pres.core_properties.title = "How Much Shrinkage? What Makes a Linear Concept Probe a Reliable Alarm"
    pres.core_properties.author = "Mohammed Balkhair, Turki AlSuhaibani, Saeed Asiri"
    pres.save(OUT)
    print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB, {len(pres.slides)} slides)")


if __name__ == "__main__":
    main()
