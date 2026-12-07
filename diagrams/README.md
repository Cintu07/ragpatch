# diagrams

two things live here. render.py draws every chart from the json files
in results. handbook holds a one page systems sheet for the folded
engine, drawn by hand in svg.

## charts

```powershell
python diagrams/render.py
```

each chart comes out as png and svg in a dark and a light theme under
results/diagrams. style.py holds the palette, the type scale and the
title block, so a colour means the same config in every chart. green
is the folded engine, amber is relevance patching, grey is the
reference, blue is the reference with grouped batches.

1. ablation shows what grouping buys and what folding adds on the
   primary cell, with every repeat drawn as a dot.
2. cells shows reference against the folded engine on all four cells.
3. memory plots peak vram against wall time for every run.
4. relp_layers draws per layer scores against exact patching. it is
   the chart that shows relevance patching fixing mlp0.
5. relp_speed compares batch twenty timings on a log scale.

a chart whose input json is missing gets skipped with a printed
reason.

## handbook

```powershell
pwsh diagrams/handbook/render.ps1 diagrams/handbook/ragpatch-2.1.html
```

the page follows a 1969 operations handbook systems data page. black
ink only. render.ps1 drives headless chrome or edge, writes a pdf and
a png, and exits 3 if the page overflows, because the page clips
overflow without any warning of its own. every number on it comes from
results/benchmark_gpt2_ioi.json, mib_engine.py or the eap ig hook
code, so a new benchmark run means editing the table by hand. routed
gothic sets the drawing labels and letter gothic sets the checklist,
and the licence files for both sit in the fonts folder next to the
page.
