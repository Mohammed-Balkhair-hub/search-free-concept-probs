"""Build the CS 394E final-presentation deck, speaker notes and rehearsal script.

One source of truth: every slide's HTML, its speaker note and its planned time
live in SLIDES below. Running this script writes
  - presentation.html      (the deck; press N for notes, arrows to navigate)
  - rehearsal_script.md    (the three speaker blocks with clocks and word counts)

Numbers come from the final report draft (report/final/main.pdf, branch
final-report-draft, built from the frozen results file).
"""
import math
import re
from pathlib import Path

from anim_slide import ANIM_CSS, ANIM_JS, anim_html

HERE = Path(__file__).parent
WPM = 130

# --------------------------------------------------------------------------
# Colours (also defined as CSS variables in the deck)
# --------------------------------------------------------------------------
PERSONA = "#0B7A75"   # teal
AIRISK = "#C47A12"    # ochre
HALLU = "#4A5A7A"     # slate
ALARM = "#D3263A"     # red: threshold on the fitting data / broken promise
OK = "#9AA0A8"        # grey: correct use
INK = "#16181D"
MUTED = "#6B6F78"
RULE = "#D9D5CA"

FONT_MONO = "IBM Plex Mono, monospace"
FONT_SANS = "IBM Plex Sans, sans-serif"


def svg_text(x, y, s, size=28, fill=INK, anchor="middle", weight=400, mono=False, extra=""):
    fam = FONT_MONO if mono else FONT_SANS
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>')


# --------------------------------------------------------------------------
# Charts (inline SVG, authored in stage pixels)
# --------------------------------------------------------------------------

def chart_trap2():
    """Mass-mean AUROC against the number of Yes-matching fit items (persona)."""
    W, H = 1060, 560
    x0, x1, y0, y1 = 120, 1000, 470, 50          # plot box
    def X(k):  # 241..257 proportional
        return x0 + (k - 238) / (260 - 238) * (x1 - x0)
    def Y(v):  # 0.6..1.0
        return y0 - (v - 0.6) / 0.4 * (y0 - y1)
    g = []
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        g.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(x0 - 18, Y(v) + 9, f"{v:.1f}", 26, MUTED, "end", mono=True))
    # covariance-corrected band 0.986-0.991
    g.append(f'<rect x="{x0}" y="{Y(0.991):.1f}" width="{x1 - x0}" height="{Y(0.986) - Y(0.991):.1f}" fill="{OK}" opacity="0.55"/>')
    g.append(svg_text(x1, Y(0.991) - 16, "oas, cvlr: 0.986–0.991", 28, MUTED, "end", mono=True))
    pts = [(241, 0.687, "seed 22"), (250, 0.900, "seed 11"), (257, 0.676, "seed 33")]
    path = " ".join(f"{'M' if i == 0 else 'L'}{X(k):.1f},{Y(v):.1f}" for i, (k, v, _) in enumerate(pts))
    g.append(f'<path d="{path}" fill="none" stroke="{PERSONA}" stroke-width="5" class="draw"/>')
    for k, v, s in pts:
        g.append(f'<circle cx="{X(k):.1f}" cy="{Y(v):.1f}" r="13" fill="{PERSONA}"/>')
        g.append(svg_text(X(k), Y(v) - 30 if v > 0.8 else Y(v) + 52, f"{v:.3f}", 34, PERSONA, weight=600, mono=True))
        g.append(svg_text(X(k), y0 + 44, f"{k}", 30, INK, mono=True))
        g.append(svg_text(X(k), y0 + 80, s, 24, MUTED))
    g.append(svg_text((x0 + x1) / 2, y0 + 124, "Yes-matching items among 500 fitting items (balanced = 250)", 26, MUTED))
    g.append(svg_text(30, (y0 + y1) / 2, "mass-mean AUROC", 26, MUTED, extra=f'transform="rotate(-90 30 {(y0 + y1) / 2})"'))
    return f'<svg viewBox="0 0 {W} {H + 70}" width="{W}" height="{H + 70}">{"".join(g)}</svg>'


def log_axis_x(v, x0, W, lo=-4, hi=0):
    return x0 + (math.log10(v) - lo) / (hi - lo) * W


def chart_axis():
    """The lambda axis with every estimator placed on it (log scale)."""
    Wt, Ht = 1680, 430
    x0, W, ya = 60, 1560, 210
    X = lambda v: log_axis_x(v, x0, W)
    g = []
    # gradient bar
    g.append('<defs><linearGradient id="axg" x1="0" x2="1"><stop offset="0" stop-color="#D3263A" stop-opacity="0.25"/>'
             '<stop offset="0.55" stop-color="#9AA0A8" stop-opacity="0.18"/><stop offset="1" stop-color="#D3263A" stop-opacity="0.25"/></linearGradient></defs>')
    g.append(f'<rect x="{x0}" y="{ya - 14}" width="{W}" height="28" rx="14" fill="url(#axg)"/>')
    for v, lab in ((1e-4, "0.0001"), (1e-3, "0.001"), (1e-2, "0.01"), (1e-1, "0.1"), (1, "1")):
        g.append(f'<line x1="{X(v):.1f}" y1="{ya + 18}" x2="{X(v):.1f}" y2="{ya + 34}" stroke="{MUTED}" stroke-width="2"/>')
        g.append(svg_text(X(v), ya + 68, lab, 26, MUTED, mono=True))
    g.append(svg_text(x0 + W / 2, ya + 112, "shrinkage λ  (log scale)", 26, MUTED))
    # formula range lw / oas
    a, b = X(0.0002), X(0.016)
    g.append(f'<rect x="{a:.1f}" y="{ya - 22}" width="{b - a:.1f}" height="44" rx="22" fill="{INK}" opacity="0.88"/>')
    g.append(svg_text((a + b) / 2, ya - 44, "lw, oas: formula, ≈ 0.0002–0.016 at n = 1,000", 30, INK, weight=600))
    # fixed lambda, greyed
    g.append(f'<circle cx="{X(0.1):.1f}" cy="{ya}" r="17" fill="none" stroke="{OK}" stroke-width="5" stroke-dasharray="6 5"/>')
    g.append(svg_text(X(0.1), ya - 44, "fixed λ = 0.1", 30, OK, weight=600))
    # mass-mean
    g.append(f'<circle cx="{X(1):.1f}" cy="{ya}" r="19" fill="{INK}"/>')
    g.append(svg_text(X(1) - 10, ya - 44, "mm: λ = 1", 30, INK, "end", weight=600))
    # end captions
    g.append(svg_text(x0, 40, "← trust the covariance: plain LDA", 30, ALARM, "start", weight=600))
    g.append(svg_text(x0, 80, "fits its training rows too well (D ≥ 896 > n ≤ 1,000)", 26, MUTED, "start"))
    g.append(svg_text(x0 + W, 40, "ignore the covariance: mass-mean →", 30, ALARM, "end", weight=600))
    g.append(svg_text(x0 + W, 80, "follows the token trap", 26, MUTED, "end"))
    return f'<svg viewBox="0 0 {Wt} {Ht}" width="{Wt}" height="{Ht}">{"".join(g)}</svg>'


def bars_auroc():
    """Slide 7 left: test AUROC per estimator and family (axis 0.90-1.00)."""
    W, H = 760, 560
    x0, x1, y0, y1 = 150, 740, 450, 60
    Y = lambda v: y0 - (v - 0.9) / 0.1 * (y0 - y1)
    data = [("lw", 0.973, 0.959), ("oas", 0.988, 0.958), ("cvlr", 0.991, 0.980)]
    g = []
    for v in (0.90, 0.95, 1.00):
        g.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(x0 - 16, Y(v) + 9, f"{v:.2f}", 26, MUTED, "end", mono=True))
    gw = (x1 - x0) / 3
    bw = 74
    for i, (name, p, r) in enumerate(data):
        cx = x0 + gw * (i + 0.5)
        for j, (v, col) in enumerate(((p, PERSONA), (r, AIRISK))):
            bx = cx - bw - 4 if j == 0 else cx + 4
            g.append(f'<rect class="grow" x="{bx:.1f}" y="{Y(v):.1f}" width="{bw}" height="{y0 - Y(v):.1f}" fill="{col}"/>')
            g.append(svg_text(bx + bw / 2, Y(v) - 12, f"{v:.3f}", 24, col, weight=600, mono=True))
        g.append(svg_text(cx, y0 + 46, name, 32, INK, weight=600, mono=True))
    g.append(svg_text(x0 - 132, (y0 + y1) / 2, "test AUROC", 26, MUTED, extra=f'transform="rotate(-90 {x0 - 132} {(y0 + y1) / 2})"'))
    g.append(svg_text((x0 + x1) / 2, y0 + 96, "axis starts at 0.90", 22, MUTED))
    return f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">{"".join(g)}</svg>'


def bars_fpr():
    """Slide 7 right: real FPR on test, persona, log scale, theta on thr vs on fit."""
    W, H = 900, 560
    x0, x1, y0, y1 = 150, 760, 450, 50
    Y = lambda v: y0 - (math.log10(v) + 2) / 2 * (y0 - y1)
    data = [("mm", 0.025, 0.026, "1×"), ("lw", 0.026, 0.420, "21×"),
            ("oas", 0.026, 0.192, "10×"), ("cvlr", 0.028, 0.068, "3×")]
    g = []
    for v, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1")):
        g.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(x0 - 16, Y(v) + 9, lab, 26, MUTED, "end", mono=True))
    gw = (x1 - x0) / 4
    bw = 66
    for i, (name, thr, fit, mult) in enumerate(data):
        cx = x0 + gw * (i + 0.5)
        g.append(f'<rect class="grow" x="{cx - bw - 4:.1f}" y="{Y(thr):.1f}" width="{bw}" height="{y0 - Y(thr):.1f}" fill="{OK}"/>')
        g.append(f'<rect class="grow" x="{cx + 4:.1f}" y="{Y(fit):.1f}" width="{bw}" height="{y0 - Y(fit):.1f}" fill="{ALARM}"/>')
        g.append(svg_text(cx + 4 + bw / 2, Y(fit) - 14, mult, 32, ALARM, weight=700, mono=True))
        g.append(svg_text(cx, y0 + 46, name, 32, INK, weight=600, mono=True))
    yp = Y(0.02)
    g.append(f'<line x1="{x0}" y1="{yp:.1f}" x2="{x1}" y2="{yp:.1f}" stroke="{INK}" stroke-width="3" stroke-dasharray="12 8"/>')
    g.append(svg_text(x1 + 10, yp - 6, "promised", 22, INK, "start", mono=True))
    g.append(svg_text(x1 + 10, yp + 22, "0.02", 22, INK, "start", mono=True))
    g.append(svg_text(x0 - 120, (y0 + y1) / 2, "real FPR on test (log)", 26, MUTED, extra=f'transform="rotate(-90 {x0 - 120} {(y0 + y1) / 2})"'))
    return f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">{"".join(g)}</svg>'


def bars_recall():
    """Slide 8: recall at 2% FPR (theta on thr), axis 0.5-1.0."""
    W, H = 1080, 600
    x0, x1, y0, y1 = 110, 1060, 480, 60
    Y = lambda v: y0 - (v - 0.5) / 0.5 * (y0 - y1)
    data = [("lw", 0.833, 0.769), ("oas", 0.914, 0.765), ("cvlr", 0.927, 0.874)]
    g = []
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        g.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(x0 - 16, Y(v) + 9, f"{v:.1f}", 26, MUTED, "end", mono=True))
    gw = (x1 - x0) / 3
    bw = 110
    for i, (name, p, r) in enumerate(data):
        cx = x0 + gw * (i + 0.5)
        for j, (v, col) in enumerate(((p, PERSONA), (r, AIRISK))):
            bx = cx - bw - 6 if j == 0 else cx + 6
            g.append(f'<rect class="grow" x="{bx:.1f}" y="{Y(v):.1f}" width="{bw}" height="{y0 - Y(v):.1f}" fill="{col}"/>')
            g.append(svg_text(bx + bw / 2, Y(v) - 14, f"{v:.3f}", 30, col, weight=600, mono=True))
        g.append(svg_text(cx, y0 + 50, name, 34, INK, weight=600, mono=True))
    g.append(svg_text(x0 - 80, (y0 + y1) / 2, "recall at 2% FPR", 26, MUTED, extra=f'transform="rotate(-90 {x0 - 80} {(y0 + y1) / 2})"'))
    g.append(svg_text((x0 + x1) / 2, y0 + 100, "θ on the separate thr split · axis starts at 0.5", 22, MUTED))
    return f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}">{"".join(g)}</svg>'


def slope_learning():
    """Slide 9: AI-risk recall at n = 50 and n = 1,000."""
    W, H = 980, 620
    xa, xb, y0, y1 = 250, 800, 520, 60
    Y = lambda v: y0 - (v - 0.70) / 0.20 * (y0 - y1)
    g = []
    for v in (0.70, 0.75, 0.80, 0.85, 0.90):
        g.append(f'<line x1="{xa - 80}" y1="{Y(v):.1f}" x2="{xb + 60}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(xa - 96, Y(v) + 9, f"{v:.2f}", 26, MUTED, "end", mono=True))
    for name, a, b, dash in (("cvlr", 0.752, 0.874, ""), ("oas", 0.738, 0.765, 'stroke-dasharray="16 10"')):
        g.append(f'<line class="draw" x1="{xa}" y1="{Y(a):.1f}" x2="{xb}" y2="{Y(b):.1f}" stroke="{AIRISK}" stroke-width="6" {dash}/>')
        for x, v, anc, dx in ((xa, a, "end", -22), (xb, b, "start", 22)):
            g.append(f'<circle cx="{x}" cy="{Y(v):.1f}" r="12" fill="{AIRISK}"/>')
            dy = 10 if not (x == xa) else (-10 if name == "cvlr" else 30)
            g.append(svg_text(x + dx, Y(v) + dy, f"{v:.3f}", 30, AIRISK, anc, 600, mono=True))
        g.append(svg_text(xb + 130, Y(b) + 10, name, 32, INK, "start", 600, mono=True))
    # gap bracket
    ya_, yb_ = Y(0.874), Y(0.765)
    bx = xb + 270
    g.append(f'<path d="M{bx - 14},{ya_:.1f} L{bx},{ya_:.1f} L{bx},{yb_:.1f} L{bx - 14},{yb_:.1f}" fill="none" stroke="{INK}" stroke-width="3"/>')
    g.append(svg_text(xa, y0 + 52, "n = 50", 30, INK, mono=True))
    g.append(svg_text(xb, y0 + 52, "n = 1,000", 30, INK, mono=True))
    g.append(svg_text(40, (y0 + y1) / 2, "AI-risk recall at 2% FPR", 26, MUTED, extra=f'transform="rotate(-90 40 {(y0 + y1) / 2})"'))
    return f'<svg viewBox="0 0 {W + 120} {H}" width="{W + 120}" height="{H}">{"".join(g)}</svg>'


def slope_lambda():
    """Slide 9 inset: OAS formula lambda on AI-risk, n = 50 -> 1,000 (log y)."""
    W, H = 520, 330
    xa, xb, y0, y1 = 110, 430, 270, 40
    Y = lambda v: y0 - (math.log10(v) + 2) / 2 * (y0 - y1)   # 0.01..1
    g = []
    for v, lab in ((0.01, "0.01"), (0.1, "0.1"), (1, "1")):
        g.append(f'<line x1="{xa - 30}" y1="{Y(v):.1f}" x2="{xb + 30}" y2="{Y(v):.1f}" stroke="{RULE}" stroke-width="2"/>')
        g.append(svg_text(xa - 44, Y(v) + 8, lab, 22, MUTED, "end", mono=True))
    g.append(f'<line x1="{xa}" y1="{Y(0.23):.1f}" x2="{xb}" y2="{Y(0.016):.1f}" stroke="{INK}" stroke-width="5"/>')
    for x, v in ((xa, 0.23), (xb, 0.016)):
        g.append(f'<circle cx="{x}" cy="{Y(v):.1f}" r="10" fill="{INK}"/>')
        g.append(svg_text(x, Y(v) - 22, f"{v:g}", 28, INK, weight=600, mono=True))
    g.append(svg_text(xa, y0 + 44, "n = 50", 24, MUTED, mono=True))
    g.append(svg_text(xb, y0 + 44, "1,000", 24, MUTED, mono=True))
    return f'<svg viewBox="0 0 {W} {H + 30}" width="{W}" height="{H + 30}">{"".join(g)}</svg>'


def chart_best_lambda():
    """Slide 12: best lambda per family on a log axis, fixed 0.1 dashed."""
    Wt, Ht = 1680, 420
    x0, W = 60, 1180
    X = lambda v: log_axis_x(v, x0, W, lo=-3, hi=0)
    g = []
    ya = 300
    for v, lab in ((1e-3, "0.001"), (1e-2, "0.01"), (1e-1, "0.1"), (1, "1")):
        g.append(f'<line x1="{X(v):.1f}" y1="{ya}" x2="{X(v):.1f}" y2="{ya + 16}" stroke="{MUTED}" stroke-width="2"/>')
        g.append(svg_text(X(v), ya + 52, lab, 26, MUTED, mono=True))
    g.append(f'<line x1="{x0}" y1="{ya}" x2="{x0 + W}" y2="{ya}" stroke="{MUTED}" stroke-width="2"/>')
    g.append(svg_text(x0 + W / 2, ya + 96, "λ with the best test AUROC (log scale; read off test, so descriptive)", 26, MUTED))
    rows = [("persona", PERSONA, 0.01, 0.1, 70), ("AI-risk", AIRISK, 0.1, 0.7, 150), ("hallucination", HALLU, 0.5, 0.5, 230)]
    for name, col, a, b, y in rows:
        if a == b:
            g.append(f'<circle cx="{X(a):.1f}" cy="{y}" r="20" fill="{col}"/>')
            g.append(svg_text(X(a) + 36, y + 10, f"{name}: {a:g}", 30, col, "start", 600))
        else:
            g.append(f'<rect class="grow-x" x="{X(a):.1f}" y="{y - 20}" width="{X(b) - X(a):.1f}" height="40" rx="20" fill="{col}"/>')
            lab = f"{name}: {a:g}–{b:g}"
            if name == "persona":
                g.append(svg_text(X(a) - 24, y + 10, lab, 30, col, "end", 600))
            else:
                g.append(svg_text(X(b) + 24, y + 10, lab, 30, col, "start", 600))
    xf = X(0.1)
    g.append(f'<line x1="{xf:.1f}" y1="30" x2="{xf:.1f}" y2="{ya}" stroke="{INK}" stroke-width="3" stroke-dasharray="10 8"/>')
    g.append(svg_text(xf, 22, "fixed λ = 0.1", 26, INK, mono=True))
    return f'<svg viewBox="0 0 {Wt} {Ht}" width="{Wt}" height="{Ht}">{"".join(g)}</svg>'


# --------------------------------------------------------------------------
# Slides: (id, speaker, kicker, planned seconds, html body, speaker note)
# --------------------------------------------------------------------------
SAEED, TURKI, MOHAMMED = "Saeed Asiri", "Turki AlSuhaibani", "Mohammed Balkhair"

SLIDES = []


def slide(speaker, kicker, secs, body, note, cls="", attrs=""):
    SLIDES.append(dict(speaker=speaker, kicker=kicker, secs=secs, body=body, note=note.strip(), cls=cls, attrs=attrs))


# 1 ── Title
slide(SAEED, "", 5, f"""
<div class="title-wrap">
  <div class="title-text">
    <p class="eyebrow reveal">CS 394E · Contemporary Topics in LLMs · KAUST</p>
    <h1 class="reveal">How Much Shrinkage?</h1>
    <p class="subtitle reveal">What makes a linear concept probe a reliable alarm</p>
    <p class="authors reveal">Mohammed Balkhair · Turki AlSuhaibani · Saeed Asiri</p>
    <p class="date reveal">Monday, 7 December 2026</p>
  </div>
  <div class="alarm big reveal-scale" aria-hidden="true"><span class="led"></span><span class="grille"></span></div>
</div>
""", """
We are Mohammed, Turki and Saeed. Our question: how much shrinkage?
""", cls="title")

# 1b ── How a probe is built (stepped animation, 5 key presses)
slide(SAEED, "The method", 35, anim_html(), """
[step 1] Every example is a question and an answer. We read the model at the last token.
[step 2] The text flows through all twenty-eight layers of Qwen.
[step 3] At layer eighteen we take the vector at that token: fifteen hundred and thirty-six numbers.
[step 4] Do this for hundreds of labelled examples, and you get two clouds.
[step 5] Building one needs a layer, a direction and a threshold. Everyone reports how well it ranks. We asked how well it works as an alarm.
""", cls="anim-slide", attrs=' data-steps="5"')

# 2 ── The puzzle
slide(SAEED, "The puzzle", 20, """
<h2 class="reveal">Two probes, nearly the same AUROC. Which would you deploy?</h2>
<div class="cards">
  <div class="probe-card reveal">
    <div class="alarm"><span class="led"></span><span class="grille"></span></div>
    <div><p class="card-label">Probe A</p><p class="big-num">0.973</p><p class="card-sub">test AUROC</p></div>
  </div>
  <div class="vs reveal">vs</div>
  <div class="probe-card reveal">
    <div class="alarm"><span class="led"></span><span class="grille"></span></div>
    <div><p class="card-label">Probe B</p><p class="big-num">0.991</p><p class="card-sub">test AUROC</p></div>
  </div>
</div>
<p class="caption reveal">A probe is a smoke alarm: it promises <b>2% false alarms</b>.<br>Same ranking. Which one would you put in production?</p>
""", """
So a probe is a smoke alarm. It runs on every request and promises a false-alarm rate, say two percent. Papers rate probes by AUROC, which ignores the threshold. Two probes: zero point nine seven three and zero point nine nine one. Which would you deploy?
""")

# 3 ── Question and setup
slide(SAEED, "Our question", 25, """
<h2 class="reveal">Does the amount of regularisation decide how good an alarm a probe is?</h2>
<div class="setup reveal">
  <div class="setup-col">
    <p class="setup-head">Models</p>
    <p>Qwen2.5-Instruct<br><b>0.5B · 1.5B · 7B</b></p>
    <p class="small">residual stream, last token</p>
  </div>
  <div class="setup-col wide">
    <p class="setup-head">Data</p>
    <p><span class="chip persona">25 persona</span> reads <code>Yes</code> / <code>No</code>: the answer itself</p>
    <p><span class="chip airisk">15 AI-risk</span> reads <code>)</code>: same for both answers</p>
    <p><span class="chip hallu">+ TruthfulQA, HaluEval-Dialogue</span></p>
  </div>
  <div class="setup-col">
    <p class="setup-head">Split &amp; metric</p>
    <p>fit 50% · thr 20% · test 30%</p>
    <p><b>recall at 2% FPR</b><br>+ FPR actually achieved</p>
  </div>
</div>
<div class="pipeline reveal">
  <span class="stage gate">S0 position</span><i>→</i><span class="stage">S1 layer</span><i>→</i><span class="stage">S2 direction</span><i>→</i><span class="stage">S3 threshold</span><i>→</i><span class="stage gate">S4 gates</span><i>→</i><span class="stage">S5 operating point</span>
  <span class="pipe-note">orange = can reject a probe or a dataset</span>
</div>
""", """
Our question: does the amount of regularisation decide how good an alarm a probe is? Three Qwen sizes, forty concepts in two families. Persona answers end in Yes or No, so the probe reads the answer itself. AI-risk answers end in a bracket, the same token for both. Plus two hallucination datasets.
""")

# 4 ── Trap 1
slide(SAEED, "Trap 1", 25, f"""
<h2 class="reveal">Trap 1: a near-perfect score can come from the wrong signal.</h2>
<div class="trap1">
  <div class="example reveal">
    <p class="ex-q">HaluEval-QA · “…a hotel company that has a head office in what city?”</p>
    <p class="ex-a ok-a"><span>correct</span> Delhi</p>
    <p class="ex-a bad-a"><span>hallucinated</span> The Oberoi family's hotel company is based in Mumbai.</p>
  </div>
  <div class="hbars reveal">
    <div class="hbar"><p>9 surface features, <b>no model</b></p><div class="track"><div class="fill grey" style="--w:{(0.984 - 0.5) / 0.5 * 100:.1f}%"></div></div><p class="num">0.984</p></div>
    <div class="hbar"><p>our probe</p><div class="track"><div class="fill ink" style="--w:{(0.996 - 0.5) / 0.5 * 100:.1f}%"></div></div><p class="num">0.996</p></div>
    <p class="axis-note">AUROC, axis from 0.5 (chance) to 1.0</p>
  </div>
</div>
<div class="stamp reveal">Rejected by the surface gate on every seed: no result uses it</div>
""", """
Our gates caught the first trap. In HaluEval-QA, hallucinated answers are usually longer. Nine surface features, with no model at all, score zero point nine eight four. Our probe scores zero point nine nine six. It is mostly a length detector. Our surface gate rejects this dataset on every seed.
""")

# 5 ── Trap 2
slide(SAEED, "Trap 2", 50, f"""
<h2 class="reveal">Trap 2: a 2% imbalance in one token broke the simplest probe.</h2>
<div class="two-col">
  <div class="reveal">{chart_trap2()}</div>
  <div class="side">
    <p class="side-big reveal"><span class="persona-t">0.900</span> → <span class="persona-t">0.687</span></p>
    <p class="side-text reveal">Mass-mean on persona, balanced split vs a split <b>off by under 2%</b>. Same at 0.5B and 7B.</p>
    <p class="side-text reveal"><span class="airisk-t">AI-risk</span> is the control: it reads <code>)</code> for both answers, and mass-mean does not move.</p>
    <p class="lesson reveal">Midterm: we blamed the estimator. It was the split.</p>
  </div>
</div>
""", """
The second trap was our own midterm mistake. We blamed mass-mean for being weak. It was our split. The probe reads the Yes or No token. A balanced split has two hundred and fifty Yes-matching items out of five hundred. Our seeds had two fifty, two forty-one and two fifty-seven. Mass-mean scores zero point nine on the balanced split, and zero point six eight seven and zero point six seven six on the others. Covariance-corrected probes do not move. AI-risk, which reads the same token for both answers, is the control. Covariance correction protects against that trap. But how much correction is right? Turki.
""")

# 6 ── One axis
slide(TURKI, "Finding 1", 50, f"""
<h2 class="reveal">Every probe we compare sits on one axis: how much to trust the covariance.</h2>
<div class="reveal axis-wrap">{chart_axis()}</div>
<div class="axis-foot reveal">
  <p class="lr"><b>Logistic regression</b>, penalty plays the same role: <code>cvlr</code> tuned per concept (5-fold) · <code>copylr</code> penalty 30, copied</p>
  <p class="formula">β = Σ̂(λ)<sup>−1</sup>(μ<sub>+</sub> − μ<sub>−</sub>),&nbsp;&nbsp; Σ̂(λ) = (1−λ)S + λ·(tr S / D)·I</p>
</div>
""", """
Thanks, Saeed. Every probe we compare sits on one axis. The knob is lambda: how much we shrink the covariance. At lambda one, we ignore it. That is mass-mean, which falls for Saeed's token trap. At lambda zero, we trust it fully. That is plain LDA. It fits its training rows too well, because we have more dimensions than rows. Ledoit-Wolf and OAS pick lambda by formula. At a thousand rows, it is tiny: zero point zero zero zero two to zero point zero one six. CV-LR is logistic regression tuned per concept, and Copy-LR copies one penalty, thirty. Their penalty plays the same role. Remember the grey point.
""")

# 7 ── Same ranking, different alarm
slide(TURKI, "Finding 1", 65, f"""
<h2 class="reveal">Same ranking, very different alarm.</h2>
<div class="f1">
  <div class="panel reveal"><p class="panel-head">Ranking: a tie &nbsp;<span class="legend"><i class="sw persona"></i>persona <i class="sw airisk"></i>AI-risk</span></p>{bars_auroc()}</div>
  <div class="panel reveal"><p class="panel-head">Alarm (persona): <span class="okc">θ on separate split</span> vs <span class="alc">θ on fitting data</span></p>{bars_fpr()}</div>
</div>
<div class="answer reveal">
  <p>Probe A = <code>lw</code>: fires on <b class="alc">42%</b> of harmless inputs · Probe B = <code>cvlr</code>: <b>6.8%</b></p>
  <p class="small">AI-risk, θ on fitting data: 12×, 12×, 3× · θ on a separate split: all 0.025–0.030</p>
</div>
""", """
Now, Saeed's puzzle. On the left, AUROC. LW, OAS and CV-LR are within zero point zero one eight on persona, and zero point zero two two on AI-risk. A tie. On the right, what the alarm user sees: the real false-alarm rate on new data. The dashed line is the two percent promise. With the threshold on a separate split, every probe lands between two point five and three percent. Fine. Set it on the fitting data, and the tie breaks. LW fires on forty-two percent of harmless inputs: twenty-one times the promise. OAS ten times. CV-LR three times. AI-risk: twelve, twelve, three. So probe A fires on forty-two percent, probe B on six point eight. Why? The less a probe is regularised, the better it separates its own fitting rows. A threshold set there lands in the wrong place.
""")

# 8 ── Recall
slide(TURKI, "Finding 1", 45, f"""
<h2 class="reveal">Even with a proper threshold, the AUROC tie breaks.</h2>
<div class="two-col">
  <div class="reveal">{bars_recall()}</div>
  <div class="side">
    <p class="callout reveal"><span>0.022</span> AUROC<br>→ <span class="airisk-t">0.109</span> recall</p>
    <p class="side-text reveal">Spread between <code>lw</code>, <code>oas</code>, <code>cvlr</code> on <span class="airisk-t">AI-risk</span>.</p>
    <p class="legend reveal"><i class="sw persona"></i>persona&nbsp;&nbsp;<i class="sw airisk"></i>AI-risk</p>
  </div>
</div>
""", """
You might say: just use a separate threshold split. We do. Even then, the tie breaks. This is recall at two percent false alarms. Persona: LW zero point eight three three, OAS zero point nine one four, CV-LR zero point nine two seven. AI-risk: LW zero point seven six nine, OAS zero point seven six five, CV-LR zero point eight seven four. A spread of zero point zero two two in AUROC becomes zero point one zero nine in recall. So why does the closed-form probe fall behind on AI-risk, and can we fix it without a search? Mohammed.
""")

# 9 ── Stops learning
slide(MOHAMMED, "Finding 2", 45, f"""
<h2 class="reveal">On AI-risk concepts, the closed-form probe stops learning.</h2>
<div class="two-col f2">
  <div class="reveal">{slope_learning()}</div>
  <div class="side">
    <p class="side-big reveal">gap <span class="airisk-t">0.109</span></p>
    <p class="side-text reveal">95% CI [0.055, 0.171] · <code>cvlr</code> ahead in <b>14 / 15</b> concepts</p>
    <div class="inset reveal"><p class="inset-head">OAS formula λ on AI-risk falls as 1/n</p>{slope_lambda()}</div>
    <p class="small reveal"><span class="persona-t">Persona</span> stays close: 0.914 vs 0.927</p>
  </div>
</div>
""", """
Thanks, Turki. Here is why. We grew the fitting rows from fifty to a thousand. On AI-risk, CV-LR keeps learning: recall from zero point seven five two to zero point eight seven four. OAS barely moves: zero point seven three eight to zero point seven six five. The gap is zero point one zero nine, and CV-LR wins on fourteen of fifteen concepts. The cause is the formula. As data grows twenty times, its lambda falls from zero point two three to zero point zero one six. More data, less regularisation. On persona, the two stay close.
""")

# 10 ── Not the search
slide(MOHAMMED, "Finding 2", 20, """
<h2 class="reveal">It is not the search. It is the amount.</h2>
<div class="vs-row">
  <div class="vs-card reveal"><p class="card-label">copylr · copied, never tuned</p><p class="pair"><span>0.979</span><small>AUROC</small><span>0.872</span><small>recall</small></p></div>
  <div class="eq reveal">≈</div>
  <div class="vs-card reveal"><p class="card-label">cvlr · tuned per concept</p><p class="pair"><span>0.980</span><small>AUROC</small><span>0.874</span><small>recall</small></p></div>
</div>
<p class="caption reveal"><span class="airisk-t">AI-risk</span>, n = 1,000. The formula picks λ to estimate the covariance,<br>not to separate new data.</p>
""", """
Is it the search? No. Copy-LR uses one penalty, copied and never tuned. On AI-risk it matches CV-LR: zero point nine seven nine against zero point nine eight zero. The formula picks lambda to estimate the covariance, not to separate new data.
""")

# 11 ── Fixed lambda scoreboard
slide(MOHAMMED, "The test", 40, """
<h2 class="reveal">We tested it: one fixed λ = 0.1, pass rule written first.</h2>
<p class="setup-line reveal">λ chosen on one pilot cell (1.5B, layer 18) · <b>12 confirmation rows</b> fixed before running them</p>
<table class="score reveal">
  <thead><tr><th></th><th>beats the formula</th><th>within 0.02 AUROC of tuned</th></tr></thead>
  <tbody>
    <tr class="r-airisk"><td>AI-risk · 5 rows</td><td><b class="yes">5 / 5</b> <small>+0.039 to +0.158 recall</small></td><td><b class="yes">5 / 5</b></td></tr>
    <tr class="r-hallu"><td>Hallucination · 2</td><td><b class="yes">2 / 2</b> <small>+0.071 TQA, +0.222 HaluEval-D</small></td><td><b class="no">0 / 2</b> <small>0.027–0.035 behind</small></td></tr>
    <tr class="r-persona"><td>Persona · 5 rows</td><td><b class="mid">mixed</b> <small>higher 2, lower 2 (≤ 0.031), same 1</small></td><td><b class="yes">5 / 5</b></td></tr>
  </tbody>
  <tfoot><tr><td>Overall</td><td><b>9 / 12</b></td><td><b>10 / 12</b></td></tr></tfoot>
</table>
""", """
We tested it. We replaced the formula with one fixed lambda, zero point one, chosen on a pilot cell. Then we fixed twelve confirmation rows and the pass rule, before running them. On AI-risk, the fixed lambda beats the formula in five of five rows, and comes within zero point zero two AUROC of CV-LR in all five. On hallucination data it beats the formula but stays behind CV-LR. On persona it does not help consistently. Better than the formula in nine of twelve, matching CV-LR in ten.
""")

# 12 ── Compromise
slide(MOHAMMED, "The test", 15, f"""
<h2 class="reveal">One constant is a compromise: the best λ depends on the concept family.</h2>
<div class="reveal">{chart_best_lambda()}</div>
<p class="callout-line reveal">At its best λ, the closed form is within <b>0.002 AUROC</b> of tuned in all 14 rows. A per-concept search still wins.</p>
""", """
But one constant is a compromise. The best lambda differs by family. At its best lambda, the closed form is within zero point zero zero two of CV-LR. A per-concept search still wins.
""")

# 13 ── What didn't work + takeaways
slide(MOHAMMED, "Lessons", 40, """
<h2 class="reveal">What didn't work, and what we would tell a practitioner.</h2>
<div class="lessons">
  <div class="didnt reveal">
    <p class="half-head alc">What didn't work</p>
    <p><b>Transfer</b> TruthfulQA ↔ HaluEval-D: AUROC <b>0.79–0.93 → 0.51–0.68</b>, every estimator. No regularisation fixes a dataset change.</p>
    <p><b>Fixed λ</b> doesn't replace the search; at n = 50 the formula is better.</p>
  </div>
  <div class="deploy reveal">
    <p class="half-head">If you deploy a probe</p>
    <ol>
      <li>Set θ on rows the probe wasn't fitted on.</li>
      <li>With a few hundred rows or more, don't let a covariance formula pick the shrinkage.</li>
      <li>Balance the answer token, or correct for covariance.</li>
      <li>Report by concept family, and recall at your FPR, not just AUROC.</li>
    </ol>
  </div>
</div>
<p class="thanks reveal">Thank you. Questions?</p>
""", """
What did not work. Probes do not transfer between the two hallucination datasets: AUROC drops to zero point five one to zero point six eight. And the fixed lambda does not replace the search. If you deploy a probe: set the threshold on rows it was not fitted on. With a few hundred rows or more, do not let a covariance formula pick the shrinkage. Balance the answer token, or correct for covariance. And report recall at your false-alarm rate, per family. Thank you.
""")

# ── Backup slides (not timed)
TAB3 = [
    ("1.5B*", "MWE", 18, "persona", "1,000", ".988", ".991", ".991", ".914", ".922", ".927", ".192", ".041", ("f", "f")),
    ("1.5B*", "MWE", 18, "AI-risk", "1,000", ".958", ".975", ".980", ".765", ".851", ".874", ".247", ".089", ("f", "f")),
    ("0.5B", "MWE", 16, "persona", "1,000", ".978", ".978", ".980", ".843", ".835", ".851", ".117", ".035", ("b", "o")),
    ("0.5B", "MWE", 16, "AI-risk", "1,000", ".892", ".922", ".921", ".457", ".583", ".575", ".190", ".066", ("f", "f")),
    ("0.5B", "MWE", 14, "persona", "1,000", ".979", ".975", ".979", ".846", ".816", ".837", ".112", ".034", ("o", "o")),
    ("0.5B", "MWE", 14, "AI-risk", "1,000", ".863", ".891", ".891", ".358", ".448", ".459", ".186", ".081", ("f", "f")),
    ("1.5B", "MWE", 16, "persona", "1,000", ".983", ".981", ".985", ".875", ".850", ".890", ".159", ".037", ("o", "o")),
    ("1.5B", "MWE", 16, "AI-risk", "1,000", ".877", ".916", ".922", ".403", ".560", ".588", ".286", ".116", ("f", "f")),
    ("7B", "MWE", 18, "persona", "1,000", ".995", ".998", ".997", ".961", ".981", ".975", ".429", ".080", ("f", "f")),
    ("7B", "MWE", 18, "AI-risk", "1,000", ".965", ".977", ".985", ".814", ".853", ".891", ".445", ".236", ("f", "f")),
    ("7B", "MWE", 16, "persona", "1,000", ".992", ".997", ".996", ".946", ".975", ".972", ".409", ".070", ("f", "f")),
    ("7B", "MWE", 16, "AI-risk", "1,000", ".957", ".970", ".981", ".775", ".824", ".862", ".449", ".230", ("f", "f")),
    ("1.5B", "TruthfulQA", 18, "one concept", "818", ".864", ".897", ".932", ".343", ".414", ".512", ".261", ".176", ("f", "f")),
    ("1.5B", "HaluEval-D", 18, "one concept", "1,000", ".840", ".891", ".918", ".188", ".410", ".542", ".280", ".171", ("f", "f")),
]


def tab3_html():
    fam_cls = {"persona": "r-persona", "AI-risk": "r-airisk", "one concept": "r-hallu"}
    rows = []
    for r in TAB3:
        model, data, layer, fam, n, ao, af, ac, ro, rf, rc, fo, ff, bold = r
        def b(v, which, pos):  # bold the better of oas and fixed (from the report table)
            return f"<b>{v}</b>" if which in ("f", "b") and pos == "f" or which in ("o", "b") and pos == "o" else v
        auc_o = b(ao, bold[0], "o"); auc_f = b(af, bold[0], "f")
        rec_o = b(ro, bold[1], "o"); rec_f = b(rf, bold[1], "f")
        rows.append(f'<tr class="{fam_cls[fam]}"><td>{model}</td><td>{data}</td><td>{layer}</td><td>{fam}</td><td>{n}</td>'
                    f'<td>{auc_o}</td><td>{auc_f}</td><td>{ac}</td><td>{rec_o}</td><td>{rec_f}</td><td>{rc}</td><td>{fo}</td><td>{ff}</td></tr>')
    return ('<table class="tab3"><thead><tr><th>Model</th><th>Data</th><th>Layer</th><th>Family</th><th>n</th>'
            '<th colspan="3">test AUROC<br><small>oas · fixed · cvlr</small></th><th colspan="3">recall at 2% FPR<br><small>oas · fixed · cvlr</small></th>'
            '<th colspan="2">FPR, θ on fit<br><small>oas · fixed</small></th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")


slide(None, "Backup B1", 0, f"""
<h2 class="small-h">B1 · Fixed λ = 0.1 vs the OAS formula vs tuned <code>cvlr</code> (Table 3)</h2>
{tab3_html()}
<p class="foot">* pilot cell, on which λ was chosen; all other rows fixed before they were run. Bold: the better of oas and fixed. Means over concepts and 3 seeds.</p>
""", "Backup. Full fixed-lambda table from the report.", cls="backup")

slide(None, "Backup B2", 0, """
<h2 class="small-h">B2 · Whether the layer matters depends on what the read token carries</h2>
<div class="kv-grid">
  <div class="kv persona-b"><p class="kv-h">Persona · reads Yes / No</p><p class="kv-big">0.94</p><p>oas AUROC already at <b>layer 1</b></p><p class="kv-big2">0.89 → 0.93</p><p><code>cvlr</code> recall, layer 16 → 18</p></div>
  <div class="kv airisk-b"><p class="kv-h">AI-risk · reads )</p><p class="kv-big">0.78 → 0.96</p><p>oas AUROC, layer 12 → layer 18</p><p class="kv-big2">0.59 → 0.87</p><p><code>cvlr</code> recall, layer 16 → 18</p></div>
</div>
<p class="foot">Qwen2.5-1.5B, 3 seeds. Layer 18 = swept (lowest layer within 0.005 of the best on 6 held-out concepts); layer 16 = copied (0.57 of the depth).</p>
""", "Backup. Layer finding.", cls="backup")

slide(None, "Backup B3", 0, """
<h2 class="small-h">B3 · Model size: test AUROC at each model's swept layer (Table 4)</h2>
<table class="tab4">
  <thead><tr><th></th><th colspan="2" class="persona-t">persona</th><th colspan="2" class="airisk-t">AI-risk</th></tr>
  <tr><th>Model</th><th>oas</th><th>cvlr</th><th>oas</th><th>cvlr</th></tr></thead>
  <tbody>
    <tr><td>Qwen2.5-0.5B</td><td>0.978</td><td>0.980</td><td>0.892</td><td>0.921</td></tr>
    <tr><td>Qwen2.5-1.5B</td><td>0.988</td><td>0.991</td><td>0.958</td><td>0.980</td></tr>
    <tr><td>Qwen2.5-7B</td><td>0.995</td><td>0.997</td><td>0.965</td><td>0.985</td></tr>
  </tbody>
</table>
<p class="foot">n = 1,000, 3 seeds. The gap is small on persona and larger on AI-risk at every size. We do not claim a trend with size from three models.</p>
""", "Backup. Model size table.", cls="backup")

slide(None, "Backup B4", 0, """
<h2 class="small-h">B4 · The gates: cut-offs fixed before any result</h2>
<div class="gates">
  <div class="gate-c"><p class="kv-h">Signal</p><p class="kv-big2">thr AUROC &lt; 0.65</p><p>rejects a probe that is too weak. Removed only single weak <code>mm</code> probes on single seeds; no concept.</p></div>
  <div class="gate-c"><p class="kv-h">Surface</p><p class="kv-big2">9 features ≥ 0.90</p><p>rejects a dataset solvable without the model. <b>HaluEval-QA</b> (0.984) rejected on every seed.</p></div>
  <div class="gate-c"><p class="kv-h">Random-label</p><p class="kv-big2">median &gt; 0.55</p><p>shuffled labels within items. <b>0 / 200</b> false rejections of 10 known-good probes.</p></div>
</div>
<p class="foot">S0 position check: a prompt-only probe gives exactly 0.500 on all 46 concepts.</p>
""", "Backup. Gates.", cls="backup")

slide(None, "Backup B5", 0, """
<h2 class="small-h">B5 · Limitations</h2>
<ul class="lim">
  <li>One model family (Qwen2.5), three sizes.</li>
  <li>Three seeds that share their splits across concepts.</li>
  <li>15 AI-risk concepts from one source.</li>
  <li>One concept per hallucination dataset.</li>
  <li>λ = 0.1 picked on one pilot cell after seeing its test results.</li>
  <li>No causal test: the directions are readable, not shown to be used.</li>
</ul>
""", "Backup. Limitations.", cls="backup")

slide(None, "Backup B6", 0, """
<h2 class="small-h">B6 · Compute and reproducibility</h2>
<div class="kv-grid three">
  <div class="kv"><p class="kv-big2">1 × RTX 3060 Ti</p><p>8 GB; extraction only. Fitting on CPU.</p></div>
  <div class="kv"><p class="kv-big2">0 API calls</p><p>no LLM judge</p></div>
  <div class="kv"><p class="kv-big2">223,330 rows</p><p>one frozen results file; every figure script checks its hash</p></div>
</div>
""", "Backup. Compute.", cls="backup")


# --------------------------------------------------------------------------
# Timing and word counts
# --------------------------------------------------------------------------

def words(s):
    s = re.sub(r"\[step \d\]", "", s)
    return len(re.findall(r"[A-Za-z0-9'’-]+", s))


def mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


timed = [s for s in SLIDES if s["speaker"]]
t = 0
for i, s in enumerate(SLIDES):
    s["num"] = i + 1
    if s["speaker"]:
        s["start"], s["end"] = t, t + s["secs"]
        t += s["secs"]
        s["words"] = words(s["note"])
        s["header"] = f"[{s['speaker'].split()[0].upper()} — {mmss(s['start'])}–{mmss(s['end'])}]"
TOTAL = t


# --------------------------------------------------------------------------
# HTML assembly
# --------------------------------------------------------------------------
BASE_CSS = (HERE / "viewport-base.css").read_text()   # fixed 16:9 stage rules (frontend-slides)

CSS = r"""
/* === THEME TOKENS ===
   Change colours and fonts here; every slide reads these variables. */
:root {
  --stage-bg: #22252B;
  --slide-bg: #F6F4EE;
  --paper: #F6F4EE;
  --paper-2: #ECE8DE;
  --ink: #16181D;
  --muted: #6B6F78;
  --rule: #D9D5CA;
  --persona: #0B7A75;
  --airisk: #C47A12;
  --hallu: #4A5A7A;
  --alarm: #D3263A;
  --ok: #9AA0A8;
  --font-display: 'Newsreader', serif;
  --font-body: 'IBM Plex Sans', sans-serif;
  --font-mono: 'IBM Plex Mono', monospace;
  --ease: cubic-bezier(0.16, 1, 0.3, 1);
}
* { margin: 0; padding: 0; box-sizing: border-box; }
""" + BASE_CSS + r"""

/* === SLIDE FRAME ===
   Fixed 1920x1080 layout: chrome on top and bottom, content in between. */
.slide { font-family: var(--font-body); color: var(--ink); font-size: 34px; line-height: 1.35; }
.slide::before { /* faint ruled-paper texture */
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(22,24,29,0.035) 1px, transparent 1px);
  background-size: 100% 48px;
}
.chrome { position: absolute; left: 110px; right: 110px; font-family: var(--font-mono); font-size: 22px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; letter-spacing: 0.02em; }
.chrome.top { top: 48px; }
.chrome.bottom { bottom: 40px; border-top: 2px solid var(--rule); padding-top: 14px; }
.kicker { text-transform: uppercase; letter-spacing: 0.14em; color: var(--ink); }
.speaker { display: flex; align-items: center; gap: 12px; }
.speaker .dot { width: 14px; height: 14px; border-radius: 50%; background: var(--alarm); box-shadow: 0 0 0 4px rgba(211,38,58,0.15); }
.content { position: absolute; left: 110px; right: 110px; top: 112px; bottom: 100px; display: flex; flex-direction: column; gap: 30px; }
h2 { font-family: var(--font-display); font-weight: 600; font-size: 66px; line-height: 1.08; letter-spacing: -0.01em; max-width: 1640px; }
h2.small-h { font-size: 46px; }
code { font-family: var(--font-mono); font-size: 0.9em; background: var(--paper-2); padding: 0 8px; border-radius: 6px; }
.small { font-size: 26px; color: var(--muted); }
.persona-t { color: var(--persona); font-weight: 600; }
.airisk-t { color: var(--airisk); font-weight: 600; }
.alc { color: var(--alarm); }
.okc { color: var(--ok); font-weight: 600; }

/* === ANIMATION ===
   Elements with .reveal fade up when their slide becomes active. */
.reveal { opacity: 0; transform: translateY(26px); transition: opacity .7s var(--ease), transform .7s var(--ease); }
.reveal-scale { opacity: 0; transform: scale(.85); transition: opacity .9s var(--ease), transform .9s var(--ease); }
.slide.visible .reveal, .slide.visible .reveal-scale { opacity: 1; transform: none; }
.slide.visible .reveal:nth-child(2) { transition-delay: .12s; }
.slide.visible .reveal:nth-child(3) { transition-delay: .24s; }
.slide.visible .reveal:nth-child(4) { transition-delay: .36s; }
.slide.visible .reveal:nth-child(5) { transition-delay: .48s; }
.grow { transform-box: fill-box; transform-origin: bottom; transform: scaleY(0); transition: transform 1s var(--ease) .35s; }
.grow-x { transform-box: fill-box; transform-origin: left; transform: scaleX(0); transition: transform 1s var(--ease) .35s; }
.slide.visible .grow { transform: scaleY(1); }
.slide.visible .grow-x { transform: scaleX(1); }
.draw { stroke-dasharray: 2000; stroke-dashoffset: 2000; transition: stroke-dashoffset 1.4s var(--ease) .3s; }
.slide.visible .draw { stroke-dashoffset: 0; }
.slide.visible line.draw[stroke-dasharray="16 10"] { stroke-dashoffset: 0; }
line.draw[stroke-dasharray="16 10"] { stroke-dasharray: 16 10; stroke-dashoffset: 0; }

/* === SMOKE ALARM DEVICE ===
   A geometric alarm: disc, grille rings, LED that blinks. */
.alarm { position: relative; width: 150px; height: 150px; border-radius: 50%; background: radial-gradient(circle at 40% 35%, #fff, #E4E0D6 70%); box-shadow: 0 10px 30px rgba(0,0,0,.12), inset 0 0 0 3px #D3CFC4; flex: none; }
.alarm .grille { position: absolute; inset: 30px; border-radius: 50%; background: repeating-radial-gradient(circle, transparent 0 9px, rgba(22,24,29,.13) 9px 11px); }
.alarm .led { position: absolute; top: 22px; left: 50%; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; background: var(--alarm); box-shadow: 0 0 12px var(--alarm); animation: blink 2.4s infinite; }
.alarm.big { width: 460px; height: 460px; }
.alarm.big .grille { inset: 90px; background: repeating-radial-gradient(circle, transparent 0 20px, rgba(22,24,29,.12) 20px 24px); }
.alarm.big .led { top: 60px; width: 26px; height: 26px; margin-left: -13px; }
@keyframes blink { 0%, 86%, 100% { opacity: .25; } 90% { opacity: 1; } }

/* === TITLE SLIDE === */
.slide.title .title-wrap { position: absolute; inset: 0 110px; display: flex; align-items: center; justify-content: space-between; }
.slide.title .eyebrow { font-family: var(--font-mono); font-size: 26px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); margin-bottom: 26px; }
.slide.title h1 { font-family: var(--font-display); font-size: 150px; line-height: .98; font-weight: 600; letter-spacing: -0.02em; }
.slide.title .subtitle { font-family: var(--font-display); font-style: italic; font-size: 52px; color: var(--alarm); margin: 18px 0 64px; }
.slide.title .authors { font-size: 36px; font-weight: 500; }
.slide.title .date { font-size: 30px; color: var(--muted); margin-top: 10px; }

/* === PUZZLE === */
.cards { display: flex; align-items: center; justify-content: center; gap: 70px; margin-top: 40px; }
.probe-card { display: flex; align-items: center; gap: 48px; background: #fff; border: 2px solid var(--rule); border-radius: 24px; padding: 48px 64px; box-shadow: 0 18px 40px rgba(0,0,0,.06); }
.card-label { font-family: var(--font-mono); font-size: 30px; color: var(--muted); text-transform: uppercase; letter-spacing: .1em; }
.big-num { font-family: var(--font-mono); font-size: 128px; font-weight: 600; line-height: 1; }
.card-sub { font-size: 28px; color: var(--muted); }
.vs { font-family: var(--font-display); font-style: italic; font-size: 64px; color: var(--muted); }
.caption { text-align: center; font-size: 40px; margin-top: 40px; }

/* === SETUP === */
.setup { display: grid; grid-template-columns: 1fr 1.7fr 1.1fr; gap: 28px; }
.setup-col { background: #fff; border: 2px solid var(--rule); border-radius: 20px; padding: 28px 34px; display: flex; flex-direction: column; gap: 14px; }
.setup-head { font-family: var(--font-mono); font-size: 24px; text-transform: uppercase; letter-spacing: .12em; color: var(--muted); }
.chip { display: inline-block; padding: 2px 16px; border-radius: 999px; color: #fff; font-weight: 600; font-size: 30px; }
.chip.persona { background: var(--persona); } .chip.airisk { background: var(--airisk); } .chip.hallu { background: var(--hallu); }
.pipeline { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; margin-top: 6px; }
.pipeline .stage { font-family: var(--font-mono); font-size: 26px; padding: 10px 18px; border-radius: 10px; background: var(--paper-2); }
.pipeline .stage.gate { background: #F4D6B5; }
.pipeline i { font-style: normal; color: var(--muted); }
.pipe-note { font-size: 24px; color: var(--muted); margin-left: 16px; }

/* === TRAP 1 === */
.trap1 { display: grid; grid-template-columns: 1fr 1fr; gap: 60px; align-items: center; margin-top: 10px; }
.example { background: #fff; border: 2px solid var(--rule); border-radius: 20px; padding: 34px 40px; display: flex; flex-direction: column; gap: 22px; }
.ex-q { font-size: 28px; color: var(--muted); }
.ex-a { font-size: 34px; } .ex-a span { display: inline-block; font-family: var(--font-mono); font-size: 22px; text-transform: uppercase; letter-spacing: .1em; padding: 2px 12px; border-radius: 6px; margin-right: 14px; vertical-align: middle; }
.ok-a span { background: var(--paper-2); } .bad-a span { background: var(--alarm); color: #fff; }
.hbars { display: flex; flex-direction: column; gap: 34px; }
.hbar { display: grid; grid-template-columns: 1fr 150px; column-gap: 20px; row-gap: 10px; align-items: center; }
.hbar > p:first-child { grid-column: 1 / -1; }
.hbar p { font-size: 30px; }
.hbar .track { height: 54px; background: var(--paper-2); border-radius: 10px; overflow: hidden; }
.hbar .fill { height: 100%; width: 0; transition: width 1.2s var(--ease) .4s; }
.slide.visible .hbar .fill { width: var(--w); }
.fill.grey { background: var(--ok); } .fill.ink { background: var(--ink); }
.hbar .num { font-family: var(--font-mono); font-size: 44px; font-weight: 600; }
.axis-note { font-size: 22px; color: var(--muted); }
.stamp { align-self: flex-start; font-family: var(--font-mono); font-size: 30px; font-weight: 600; color: var(--alarm); border: 4px solid var(--alarm); border-radius: 10px; padding: 12px 24px; transform: rotate(-1.5deg); }

/* === TWO-COLUMN CHART + SIDE === */
.two-col { display: flex; gap: 50px; align-items: center; }
.side { display: flex; flex-direction: column; gap: 22px; flex: 1; }
.side-big { font-family: var(--font-mono); font-size: 72px; font-weight: 600; }
.side-text { font-size: 32px; }
.lesson { font-family: var(--font-display); font-style: italic; font-size: 40px; border-left: 6px solid var(--alarm); padding-left: 22px; }
.callout { font-family: var(--font-mono); font-size: 60px; font-weight: 600; line-height: 1.2; }
.legend { font-size: 28px; color: var(--muted); }
.sw { display: inline-block; width: 26px; height: 26px; border-radius: 6px; vertical-align: -4px; margin-right: 10px; }
.sw.persona { background: var(--persona); } .sw.airisk { background: var(--airisk); }

/* === AXIS SLIDE === */
.axis-wrap { margin-top: 20px; }
.axis-foot { display: flex; flex-direction: column; gap: 14px; }
.axis-foot .lr { font-size: 30px; }
.formula { font-family: var(--font-display); font-size: 34px; color: var(--muted); }

/* === FINDING 1 === */
.f1 { display: grid; grid-template-columns: 760px 1fr; gap: 40px; }
.panel { background: #fff; border: 2px solid var(--rule); border-radius: 20px; padding: 20px 20px 0; }
.panel-head { font-size: 28px; font-weight: 600; padding-left: 14px; }
.answer { background: var(--ink); color: #fff; border-radius: 18px; padding: 18px 32px; }
.answer p { font-size: 34px; } .answer .small { color: #C9CCD2; font-size: 26px; }
.answer code { background: rgba(255,255,255,.14); }
.answer .alc { color: #FF6B7A; }

/* === FINDING 2 === */
.f2 .side { gap: 16px; }
.inset { background: #fff; border: 2px solid var(--rule); border-radius: 18px; padding: 14px 16px 0; }
.inset-head { font-size: 26px; font-weight: 600; }
.vs-row { display: flex; align-items: center; justify-content: center; gap: 50px; margin-top: 40px; }
.vs-card { background: #fff; border: 2px solid var(--rule); border-radius: 24px; padding: 40px 54px; }
.pair { display: grid; grid-template-columns: auto auto; justify-content: start; column-gap: 26px; align-items: baseline; margin-top: 16px; }
.pair span { font-family: var(--font-mono); font-size: 96px; font-weight: 600; color: var(--airisk); line-height: 1.05; }
.pair small { font-size: 28px; color: var(--muted); }
.eq { font-size: 110px; font-family: var(--font-display); color: var(--muted); }

/* === SCOREBOARD === */
.setup-line { font-size: 30px; color: var(--muted); }
table.score { width: 100%; border-collapse: collapse; font-size: 34px; }
.score th { text-align: left; font-family: var(--font-mono); font-size: 24px; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); padding: 12px 22px; }
.score td { padding: 22px; border-top: 2px solid var(--rule); }
.score tbody tr td:first-child { font-weight: 600; border-left: 12px solid; }
.score tr.r-airisk td:first-child { border-left-color: var(--airisk); color: var(--airisk); }
.score tr.r-hallu td:first-child { border-left-color: var(--hallu); color: var(--hallu); }
.score tr.r-persona td:first-child { border-left-color: var(--persona); color: var(--persona); }
.score small { font-size: 26px; color: var(--muted); margin-left: 12px; }
.score .yes { color: var(--persona); } .score .no { color: var(--alarm); } .score .mid { color: var(--muted); }
.score tfoot td { font-weight: 600; border-top: 4px solid var(--ink); }
.callout-line { font-size: 36px; }

/* === LESSONS === */
.lessons { display: grid; grid-template-columns: 1fr 1.25fr; gap: 40px; margin-top: 10px; }
.didnt, .deploy { border-radius: 22px; padding: 34px 40px; display: flex; flex-direction: column; gap: 18px; }
.didnt { background: #FBE9EB; } .deploy { background: #fff; border: 2px solid var(--rule); }
.half-head { font-family: var(--font-display); font-size: 48px; font-weight: 600; }
.didnt p, .deploy li { font-size: 31px; }
.deploy ol { padding-left: 40px; display: flex; flex-direction: column; gap: 12px; }
.thanks { font-family: var(--font-display); font-style: italic; font-size: 60px; text-align: center; }

/* === BACKUP === */
.slide.backup { --slide-bg: #EFEDE6; }
table.tab3 { width: 100%; border-collapse: collapse; font-family: var(--font-mono); font-size: 25px; }
.tab3 th { font-size: 22px; color: var(--muted); font-weight: 500; padding: 6px 10px; border-bottom: 3px solid var(--ink); text-align: center; }
.tab3 th small { font-size: 20px; }
.tab3 td { padding: 4px 10px; text-align: center; border-bottom: 1px solid var(--rule); }
.tab3 td:nth-child(6), .tab3 td:nth-child(9), .tab3 td:nth-child(12) { border-left: 2px solid var(--rule); }
.tab3 tr.r-persona td:nth-child(4) { color: var(--persona); font-weight: 600; }
.tab3 tr.r-airisk td:nth-child(4) { color: var(--airisk); font-weight: 600; }
.tab3 tr.r-hallu td:nth-child(4) { color: var(--hallu); font-weight: 600; }
.foot { font-size: 24px; color: var(--muted); }
.kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 36px; }
.kv-grid.three { grid-template-columns: 1fr 1fr 1fr; }
.kv { background: #fff; border: 2px solid var(--rule); border-radius: 20px; padding: 34px 40px; display: flex; flex-direction: column; gap: 10px; }
.kv.persona-b { border-top: 12px solid var(--persona); } .kv.airisk-b { border-top: 12px solid var(--airisk); }
.kv-h { font-family: var(--font-mono); font-size: 26px; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); }
.kv-big { font-family: var(--font-mono); font-size: 84px; font-weight: 600; }
.kv-big2 { font-family: var(--font-mono); font-size: 46px; font-weight: 600; margin-top: 10px; }
table.tab4 { border-collapse: collapse; font-family: var(--font-mono); font-size: 40px; margin: 20px auto; }
.tab4 th, .tab4 td { padding: 16px 44px; text-align: center; border-bottom: 2px solid var(--rule); }
.tab4 td:first-child { text-align: left; font-family: var(--font-body); }
.gates { display: grid; grid-template-columns: repeat(3, 1fr); gap: 30px; }
.gate-c { background: #fff; border: 2px solid var(--rule); border-top: 12px solid #E7A05A; border-radius: 20px; padding: 30px 34px; display: flex; flex-direction: column; gap: 14px; font-size: 30px; }
ul.lim { font-size: 40px; padding-left: 50px; display: flex; flex-direction: column; gap: 18px; }

/* === PRESENTER UI (outside the stage) === */
.export .progress, .export .notes-panel { display: none !important; }
.progress { position: fixed; left: 0; bottom: 0; height: 5px; background: var(--alarm); z-index: 900; transition: width .4s var(--ease); }
.notes-panel { position: fixed; left: 0; right: 0; bottom: 0; max-height: 42vh; overflow: auto; background: rgba(18,20,24,.96); color: #F1F1F1; font: 18px/1.55 'IBM Plex Sans', sans-serif; padding: 18px 28px 26px; z-index: 950; display: none; }
.notes-panel.show { display: block; }
.notes-panel .nh { font-family: 'IBM Plex Mono', monospace; color: #FF8C98; margin-bottom: 6px; }
.notes-panel .nh span { color: #9AA0A8; margin-left: 14px; }
.edit-hotzone { position: fixed; top: 0; left: 0; width: 80px; height: 80px; z-index: 10000; cursor: pointer; }
.edit-toggle { position: fixed; top: 16px; left: 16px; z-index: 10001; opacity: 0; pointer-events: none; transition: opacity .3s; border: 0; border-radius: 10px; padding: 8px 12px; background: #fff; font: 16px 'IBM Plex Mono', monospace; cursor: pointer; }
.edit-toggle.show, .edit-toggle.active { opacity: 1; pointer-events: auto; }
.edit-toggle.active { background: var(--alarm); color: #fff; }
[contenteditable="true"] { outline: 2px dashed rgba(211,38,58,.5); }
/* === PRINT / PDF ===
   Every slide prints fully drawn: no entrance animations. */
@media print {
  .progress, .notes-panel, .edit-hotzone, .edit-toggle { display: none !important; }
  @page { size: 1920px 1080px; margin: 0; }
  .reveal, .reveal-scale { opacity: 1 !important; transform: none !important; transition: none !important; }
  .grow, .grow-x { transform: none !important; transition: none !important; }
  .draw { stroke-dashoffset: 0 !important; transition: none !important; }
  .hbar .fill { width: var(--w) !important; transition: none !important; }
  .alarm .led { animation: none; opacity: 1; }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
}
"""

JS = r"""
/* === SLIDE CONTROLLER ===
   Keys: arrows / space / PageUp-Down navigate (stepped slides consume
   the next key per step), R replays a stepped slide, N toggles speaker notes,
   E toggles inline editing, Ctrl/Cmd+S saves an edited copy.
   URL hash #5 opens slide 5 (used for screenshots). */
class SlidePresentation {
  constructor() {
    this.slides = [...document.querySelectorAll('.slide')];
    this.stage = document.getElementById('deckStage');
    this.notes = document.getElementById('notes');
    this.progress = document.getElementById('progress');
    this.i = 0;
    this.scale();
    addEventListener('resize', () => this.scale());
    this.keys(); this.touch(); this.wheel();
    const [h, k] = location.hash.slice(1).split('.').map(Number);
    this.show(isNaN(h) ? 0 : h - 1);
    const s0 = stepped(this.slides[this.i]);
    if (s0 && !isNaN(k)) setStep(s0, k, true);
  }
  scale() {
    const k = Math.min(innerWidth / 1920, innerHeight / 1080);
    this.stage.style.transform = `translate(${(innerWidth - 1920 * k) / 2}px, ${(innerHeight - 1080 * k) / 2}px) scale(${k})`;
  }
  next() {
    const s = stepped(this.slides[this.i]);
    if (s && s._step < +s.dataset.steps) { this.stopReplay(); setStep(s, s._step + 1, false); }
    else this.show(this.i + 1);
  }
  prev() { this.show(this.i - 1); }
  stopReplay() { (this.timers || []).forEach(clearTimeout); this.timers = []; }
  replay() {
    const s = stepped(this.slides[this.i]); if (!s) return;
    this.stopReplay();
    if (RM) { setStep(s, +s.dataset.steps, true); return; }
    setStep(s, 0, true);
    for (let k = 1; k <= +s.dataset.steps; k++) this.timers.push(setTimeout(() => setStep(s, k, false), 250 + (k - 1) * 1700));
  }
  show(n) {
    const prev = this.i;
    this.stopReplay();
    this.i = Math.max(0, Math.min(n, this.slides.length - 1));
    const st = stepped(this.slides[this.i]);
    if (st) setStep(st, (RM || this.i < prev) ? +st.dataset.steps : 0, true);
    this.slides.forEach((s, j) => { s.classList.toggle('active', j === this.i); s.classList.toggle('visible', j === this.i); });
    this.progress.style.width = `${(this.i + 1) / this.slides.length * 100}%`;
    const s = this.slides[this.i], note = s.querySelector('aside.notes');
    this.notes.innerHTML = `<div class="nh">${s.dataset.header || 'Backup'}<span>${s.dataset.words ? s.dataset.words + ' words' : ''}</span></div>` + (note ? note.innerHTML : '');
    history.replaceState(null, '', '#' + (this.i + 1));
  }
  keys() {
    addEventListener('keydown', e => {
      if (e.target.isContentEditable) return;
      if (['ArrowRight', 'ArrowDown', ' ', 'PageDown'].includes(e.key)) { e.preventDefault(); this.next(); }
      else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); this.prev(); }
      else if (e.key === 'r' || e.key === 'R') this.replay();
      else if (e.key === 'Home') this.show(0);
      else if (e.key === 'End') this.show(this.slides.length - 1);
      else if (e.key === 'n' || e.key === 'N') this.notes.classList.toggle('show');
    });
  }
  touch() {
    let x0 = null;
    addEventListener('touchstart', e => { x0 = e.touches[0].clientX; }, { passive: true });
    addEventListener('touchend', e => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 40) (dx < 0 ? this.next() : this.prev()); x0 = null; });
  }
  wheel() {
    let lock = false;
    addEventListener('wheel', e => { if (lock || this.notes.matches(':hover')) return; lock = true; (e.deltaY > 0 ? this.next() : this.prev()); setTimeout(() => lock = false, 700); }, { passive: true });
  }
}
if (location.search.includes('export')) document.documentElement.classList.add('export');
const deck = new SlidePresentation();

/* === INLINE EDITING ===
   Hover the top-left corner or press E; edits auto-save to localStorage;
   Ctrl/Cmd+S downloads the edited HTML. */
const editor = {
  isActive: false,
  sel: '.slide h1, .slide h2, .slide p, .slide li, .slide td, .slide th',
  key: 'deck-edits-' + location.pathname,
  toggleEditMode() {
    this.isActive = !this.isActive;
    document.querySelectorAll(this.sel).forEach(el => el.contentEditable = this.isActive);
    document.getElementById('editToggle').classList.toggle('active', this.isActive);
    if (!this.isActive) this.save();
  },
  save() {
    try { const d = [...document.querySelectorAll(this.sel)].map(el => el.innerHTML); localStorage.setItem(this.key, JSON.stringify(d)); } catch (e) {}
  },
  load() {
    try { const d = JSON.parse(localStorage.getItem(this.key) || 'null'); if (!d) return; const els = document.querySelectorAll(this.sel); if (d.length === els.length) els.forEach((el, i) => el.innerHTML = d[i]); } catch (e) {}
  },
  download() {
    const html = '<!DOCTYPE html>\n' + document.documentElement.outerHTML.replace(/ contenteditable="(true|false)"/g, '');
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([html], { type: 'text/html' })); a.download = 'presentation-edited.html'; a.click();
  }
};
editor.load();
const hot = document.querySelector('.edit-hotzone'), tog = document.getElementById('editToggle');
let hideT = null;
const showTog = () => { clearTimeout(hideT); tog.classList.add('show'); };
const hideTog = () => { hideT = setTimeout(() => { if (!editor.isActive) tog.classList.remove('show'); }, 400); };
hot.addEventListener('mouseenter', showTog); hot.addEventListener('mouseleave', hideTog);
tog.addEventListener('mouseenter', showTog); tog.addEventListener('mouseleave', hideTog);
hot.addEventListener('click', () => editor.toggleEditMode());
tog.addEventListener('click', () => editor.toggleEditMode());
addEventListener('keydown', e => {
  if ((e.key === 'e' || e.key === 'E') && !e.target.isContentEditable) editor.toggleEditMode();
  if ((e.metaKey || e.ctrlKey) && e.key === 's') { e.preventDefault(); editor.save(); editor.download(); }
});
document.addEventListener('input', () => editor.save());
"""


def note_html(s):
    paras = "".join(f"<p>{p}</p>" for p in s["note"].split("\n") if p.strip())
    return f'<aside class="notes" hidden>{paras}</aside>'


def slide_html(s):
    n_main = len(timed)
    num = f"{s['num']:02d} / {n_main}" if s["speaker"] else s["kicker"].replace("Backup ", "")
    top = ""
    if s["cls"] != "title":
        who = s["speaker"] or "Backup"
        top = (f'<div class="chrome top"><span class="kicker">{s["kicker"]}</span>'
               f'<span class="speaker"><i class="dot"></i>{who}</span></div>')
    else:
        top = f'<div class="chrome top"><span></span><span class="speaker"><i class="dot"></i>{s["speaker"]}</span></div>'
    bottom = (f'<div class="chrome bottom"><span>How Much Shrinkage? · CS 394E</span><span>{num}</span></div>')
    inner = s["body"] if s["cls"] == "title" else f'<div class="content">{s["body"]}</div>'
    data = f' data-header="{s.get("header", "")}" data-words="{s.get("words", "")}"' if s["speaker"] else ""
    cls = f'slide {s["cls"]}'.strip()
    data += s.get("attrs", "")
    comment = f"\n<!-- === SLIDE {s['num']}: {s['kicker'] or 'Title'} ({s['speaker'] or 'backup'}) === -->\n"
    return f'{comment}<section class="{cls}"{data}>{top}{inner}{bottom}{note_html(s)}</section>'


html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>How Much Shrinkage? · CS 394E</title>
<!-- Fonts: Newsreader (display serif), IBM Plex Sans (body), IBM Plex Mono (numbers) -->
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&display=swap" rel="stylesheet">
<style>{CSS}{ANIM_CSS}</style>
</head>
<body>
<div class="deck-viewport">
<main class="deck-stage" id="deckStage">
{''.join(slide_html(s) for s in SLIDES)}
</main>
</div>
<div class="progress" id="progress"></div>
<div class="notes-panel" id="notes"></div>
<div class="edit-hotzone"></div>
<button class="edit-toggle" id="editToggle" title="Edit mode (E)">edit</button>
<script>{ANIM_JS}{JS}</script>
</body>
</html>
"""
(HERE / "presentation.html").write_text(html)


# --------------------------------------------------------------------------
# Rehearsal script
# --------------------------------------------------------------------------
blocks = [(SAEED, "The puzzle, the setup, and two traps"),
          (TURKI, "Finding 1: same ranking, different alarm"),
          (MOHAMMED, "Finding 2, the test, what didn't work, takeaways")]
out = ["# Rehearsal script: How Much Shrinkage?", "",
       f"CS 394E final presentation, Monday 7 December 2026. **8:00 talk + 2:00 questions, strict.** "
       f"Pace: {WPM} words per minute. Planned total: {mmss(TOTAL)}.", "",
       "How to use it: rehearse your own block alone with a timer, then all three together. "
       "The clock on each slide is where you should be when the slide ends. "
       "In the deck, press **N** to show these notes under the slides.", ""]
summary = ["| Block | Speaker | Slides | Planned | Words | Spoken at 130 wpm |", "|---|---|---|---|---|---|"]
for bi, (who, role) in enumerate(blocks, 1):
    ss = [s for s in timed if s["speaker"] == who]
    w = sum(s["words"] for s in ss)
    planned = ss[-1]["end"] - ss[0]["start"]
    summary.append(f"| {bi} | {who} | {ss[0]['num']}–{ss[-1]['num']} | {mmss(ss[0]['start'])}–{mmss(ss[-1]['end'])} ({planned} s) | {w} | {mmss(w / WPM * 60)} |")
out += summary + [""]
tw = sum(s["words"] for s in timed)
out += [f"**Total: {tw} words, {mmss(tw / WPM * 60)} spoken at {WPM} wpm, against 8:00 planned.**", ""]
for bi, (who, role) in enumerate(blocks, 1):
    ss = [s for s in timed if s["speaker"] == who]
    w = sum(s["words"] for s in ss)
    out += [f"## Block {bi}: {who} ({mmss(ss[0]['start'])}–{mmss(ss[-1]['end'])}): {role}", "",
            f"{w} words ≈ {mmss(w / WPM * 60)} at {WPM} wpm.", ""]
    for s in ss:
        out += [f"### Slide {s['num']}: {s['kicker'] or 'Title'}  ·  ends at {mmss(s['end'])}  ·  {s['secs']} s  ·  {s['words']} words", "",
                f"`{s['header']}`", "", s["note"], ""]
(HERE / "rehearsal_script.md").write_text("\n".join(out))

for s in timed:
    print(f"{s['num']:>2} {s['speaker']:<20} {s['secs']:>3}s  {s['words']:>3} words  target {round(s['secs'] * WPM / 60):>3}")
for who, _ in blocks:
    ss = [s for s in timed if s["speaker"] == who]
    print(who, sum(s['words'] for s in ss), "words", mmss(sum(s['words'] for s in ss) / WPM * 60))
print("total", tw, mmss(tw / WPM * 60), "planned", mmss(TOTAL))
