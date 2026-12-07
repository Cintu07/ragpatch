# diagrams

render.py draws every chart from the json files in results. handbook
holds one page systems sheets for the engines in the style of a 1969
operations handbook.

## charts

```powershell
python diagrams/render.py
```

each chart comes out as png and svg in a dark and a light theme under
results/diagrams. style.py holds the palette, the type scale and the
title block, so a colour means the same engine in every chart. purple
is the deferred engine, green the older folded engine, amber
relevance patching, grey the reference and blue the reference with
batches grouped by length. titles take their numbers from the data,
so a rerun cannot leave an old claim on a chart.

1. speedup puts every engine side by side on the primary cell, gpt2
   ioi, with each repeat drawn as a dot.
2. steps builds the deferred engine up one change at a time from
   results/v3/ablation_gpt2_ioi.json.
3. cells shows reference, folded and deferred on all four model and
   task cells on a log axis, with the cosine against the reference.
4. memory plots peak vram against wall time for each engine and cell.
5. relp_layers draws per layer relevance patching scores against
   exact patching, one chart per cell.
6. relp_speed compares batch twenty timings on a log scale.

a chart whose input json is missing gets skipped with a printed
reason.

## handbook

```powershell
python diagrams/handbook/fill.py --tests 34
pwsh diagrams/handbook/render.ps1 diagrams/handbook/ragpatch-3.0.html
```

page 2.2 covers the deferred engine. page-3.0.body.html holds it with
@@name@@ tokens in place of numbers, and fill.py fills them from
results/v3 and wraps the body in the stylesheet of page 2.1, which
covers the folded engine. a token left unfilled stops fill.py, so no
placeholder reaches the page. render.ps1 drives headless chrome or
edge, writes a pdf and a png, and exits 3 if the page overflows,
because the page clips overflow without any warning of its own.
routed gothic sets the drawing labels and letter gothic sets the
checklist, and the licence files for both sit in the fonts folder.
