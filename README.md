# ragpatch

fast edge attribution patching for the mib benchmark. the scores match the reference method and the wall time drops on the cells measured here.

## what it does

the mib circuit track locates the model components that matter for a task. the reference method, eap ig, runs one forward pass plus one backward pass per interpolation step and pads every batch to its longest prompt. this repo keeps the same scoring math. only the grouping changes. prompts of similar length share a batch. interpolation steps fold into the batch axis so one large pass replaces many small ones. a row cap picked from card size and model shape keeps backward memory inside the card. folded scores get checked against the reference scores before any timing is reported.

## results

all cells used 100 train examples, batch size 5, and five ig steps on an rtx 5060 laptop with 8 gb of vram. each config ran in a fresh process after one warmup pass. the gpt2 ioi row is the median of three repeats per config. the other rows are single timed runs.

| model | task | reference | ragpatch grouped | speedup | peak memory grouped |
| --- | --- | --- | --- | --- | --- |
| gpt2 small | ioi | 16.368 s | 12.380 s | 1.32 times | 6.79 gb |
| qwen2.5 0.5b | ioi | 34.273 s | 28.629 s | 1.20 times | 5.80 gb |
| gpt2 small | mcqa | 25.307 s | 21.564 s | 1.17 times | 4.74 gb |
| qwen2.5 0.5b | mcqa | 52.924 s | 48.355 s | 1.09 times | 5.34 gb |

parity on the fp32 gpt2 cells is exact to float noise, with cosine similarity 1.0 and complete overlap of the top edges. qwen runs in bf16, so parity there sits at bf16 rounding scale with cosine similarity 0.99994. peak memory rises where folding wins. on the primary cell, grouping alone on the reference bought 1.11 times. folding on top bought another 1.19 times. a relevance patching variant with one backward pass gets mlp0 right on gpt2 ioi, which plain attribution patching misses. with that node removed the two methods are level, and on gpt2 mcqa relevance patching does worse than plain gradients. it runs about four times faster than the grouped reference at batch size twenty. that number compares two estimators, since relevance patching scores edges differently from eap ig. full tables plus token counts live in [docs/results.md](docs/results.md).

![grouping and folding ablation on gpt2 ioi](results/diagrams/ablation_light.png)

![reference against folded engine on every cell](results/diagrams/cells_light.png)

the same engine as a one page systems sheet, drawn in the style of a 1969 operations handbook. `diagrams/handbook/render.ps1` builds the print pdf from the html source.

![folded attribution engine systems sheet](diagrams/handbook/ragpatch-2.1.png)

## how it works

1. grouping by length. batch stats count padded tokens against true tokens so the saving stays measurable instead of guessed.
2. folding steps into rows. each example appears once per step in a single large batch. the metric gets summed per row and divided by the batch size alone, which keeps the reference scale exact.
3. capping rows per batch. backward activations grow with rows times positions times layers times width. one cap for the whole run comes from card size plus model shape and the longest prompt, so a 24 layer model lands near ten to fifteen rows where gpt2 on ioi allows twenty five.

## run it

### tests

```powershell
python -m pytest tests -q
python scripts/run_baseline.py --selftest
```

the tests cover batching coverage, score parity, chunk planning plus randomised property checks. they run on cpu with no downloads.

### gpu setup

setup steps for windows with the rtx 5060 live in [docs/env_setup.md](docs/env_setup.md). in short it builds a python 3.12 venv and installs a cuda 12.8 torch build plus the mib extras. transformerlens stays pinned at 3.9.0 because the 4.x line removed the class that mib and eap ig import.

### baseline and benchmark

```powershell
python scripts/run_baseline.py --model gpt2 --task ioi --method EAP-IG-inputs --num-examples 100
python scripts/run_bench_cell.py --model gpt2 --task ioi --num-examples 100 --batch-size 5 --ig-steps 5
```

the baseline script times the reference code exactly as shipped. the cell driver runs each config in a fresh process because timings inside one long process drifted with allocator state between configs. the charts rebuild from those files.

```powershell
python diagrams/render.py
```

## layout

1. `src/ragpatch/batching.py` groups examples by length and counts padding waste.
2. `src/ragpatch/ig.py` folds steps into batch rows and plans chunks under a row cap.
3. `src/ragpatch/scoring.py` holds the loop version and the folded version for parity checks.
4. `src/ragpatch/mib_engine.py` runs folded eap ig and relevance patching on real mib hooks. `src/ragpatch/relp.py` holds the detach tricks behind the relevance variant.
5. `src/ragpatch/bench.py` times runs and records peak vram with hardware notes.
6. `scripts/run_baseline.py` times the reference path or runs the cpu self test.
7. `scripts/bench_folded.py` and `scripts/run_bench_cell.py` produce the cell tables. `scripts/bench_relp.py` validates relevance patching against exact patching.
8. `scripts/upload_circuits.py` pushes valid circuit folders to huggingface.
9. `docs/results.md` carries the measured tables. `docs/env_setup.md` covers setup on windows.
10. `diagrams/render.py` draws every chart from the result files. `diagrams/handbook` holds the systems sheet and its render script.

## status

### done

1. folded eap ig engine on the real mib hooks, with parity checked on four model and task cells
2. benchmark driver with fresh processes, repeats and the grouping ablation
3. relevance patching variant, checked against exact patching on gpt2 ioi
4. circuits for the three valid leaderboard pairs on huggingface, submitted to the mib queue under the method name ragpatch

### open

1. the leaderboard result. the queue is private and the entry has not shown up on the public board yet
2. repeats on every cell. only gpt2 ioi has three runs per config
3. a larger card, to see whether a higher row cap moves the speedup
4. relevance patching on more than two small models, with a validation set held out from the one used to pick its rules

## limits

this is a speed result. it is not a circuit quality record. the circuits match eap ig by construction, so quality claims stop at parity. speed claims stop at the machine measured here. folding loses once its rows outgrow the card, and folding without grouping is slower than the reference on both qwen cells. the results doc prints those cases next to the wins.

## circuits

grouped circuits for the valid leaderboard pairs are on huggingface at [pa1nz/ragpatch-circuits](https://huggingface.co/pa1nz/ragpatch-circuits), under `importances/json`. `scripts/upload_circuits.py` uploaded them. the pairs are ioi on gpt2, ioi on qwen2.5, and mcqa on qwen2.5.

## references

the benchmark paper is arxiv 2504.13151 and the relevance patching paper is arxiv 2508.21258. the reference code is the mib circuit track repo by hannamw with the eap ig repo next to it. `docs/env_setup.md` clones both into `third_party`, which stays out of git. the license is apache 2.0, the same as the reference code this builds on.
