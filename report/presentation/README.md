# Final presentation: How Much Shrinkage?

CS 394E, Monday 7 December 2026. 8:00 talk + 2:00 questions. Speakers: Saeed (slides 1–6), Turki (7–9), Mohammed (10–14); B1–B6 are backup slides.

| File | What it is |
|---|---|
| `presentation.html` | The deck. Open it in a browser and present full screen. |
| `presentation.pptx` | PowerPoint version: one rendered image per slide, with the speaker notes. The animation on slide 2 is five build slides joined by fades. |
| `presentation.pdf` | Static copy (slide 2 in its final state). |
| `rehearsal_script.md` | The three speaker blocks with clock times and word counts (130 words per minute). |
| `qa_prep.md` | Eight likely questions, each with an owner and a short answer. |
| `build_deck.py`, `anim_slide.py`, `viewport-base.css` | Generate `presentation.html` and `rehearsal_script.md`. |
| `make_pptx.py` | Generates `presentation.pptx` from the HTML (needs `python-pptx` and Google Chrome). |

## Presenting the HTML deck

- **→ / space:** next. Slide 2 is a five-step animation, and each press plays one step.
- **←:** back.
- **R:** replay the animation.
- **N:** show the speaker notes.
- **E:** edit text in place.

The fonts load from Google Fonts. Without internet the deck still works with fallback fonts, so keep the PDF as a backup.

## Changing the deck

Edit `build_deck.py` (slides, notes, timings) or `anim_slide.py` (the animation), then run:

```bash
python3 build_deck.py        # presentation.html + rehearsal_script.md
python3 make_pptx.py         # presentation.pptx
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer \
  --virtual-time-budget=6000 --print-to-pdf="$PWD/presentation.pdf" "file://$PWD/presentation.html"
```

Every number comes from the final report draft (`report/final/main.pdf`, branch `final-report-draft`).
