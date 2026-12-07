# results

## setup

rtx 5060 laptop gpu with 8 gb of vram, python 3.12, torch 2.11.0 with
cuda 12.8, transformerlens 3.9.0. the 4.x line of transformerlens
removed the hooked transformer class that the mib and eap ig code
import, so the pin matters.

every config runs in its own process through `scripts/run_bench_cell.py`,
with one warmup pass before the timed pass. a single long process
drifted with allocator state between configs, which is why each one
gets a fresh start. parity comes from the saved score tensors. the
joined tables are in `results/benchmark_*.json`.

## primary cell

gpt2 small on mib ioi, 100 train examples, batch size 5, five ig
steps. the engine picked a 25 row cap from the card size and the
longest prompt. times are medians of three repeats. each round sits
in the json.

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 16.368 s | 2.32 gb | 1.00 |
| reference, grouped batches | 14.707 s | 2.32 gb | 1.11 |
| folded, grouped batches | 12.380 s | 6.79 gb | 1.32 |

grouping by length buys 1.11 times on the reference alone. folding the
ig steps into the batch buys another 1.19 times on top. the rounds
spread wide on this laptop. one reference round took 48.6 s and one
folded round took 28.8 s, so a single run is not enough to quote.

folded scores differ from the reference by at most 2.4e-07, with cosine
similarity 1.000002 and full overlap of the top one percent of edges.

grouping cuts padding from 1980 tokens to 1755 on 1735 true tokens.
that saving is small. on this card grouping also helps because batches
come in descending length, so the caching allocator keeps reusing the
same blocks near the memory limit.

## other cells

same settings, one timed run each. qwen2.5 ioi and gpt2 mcqa ran with
a 10 row cap. qwen2.5 mcqa used the automatic cap.

| model | task | reference | folded, grouped | speedup | peak vram, folded |
| --- | --- | --- | --- | --- | --- |
| qwen2.5 0.5b | ioi | 34.273 s | 28.629 s | 1.20 | 5.80 gb |
| gpt2 small | mcqa | 25.307 s | 21.564 s | 1.17 | 4.74 gb |
| qwen2.5 0.5b | mcqa | 52.924 s | 48.355 s | 1.09 | 5.34 gb |

gpt2 mcqa matches in fp32 to within 6e-08. qwen runs in bf16, where
parity sits at rounding scale. cosine similarity is 0.99994, top one
percent overlap is 0.985, and the worst edge is off by 0.03125, one
bf16 step at the largest score magnitudes. treat the qwen circuits as the same up to reduction
order.

folding without grouping is slower than the reference on both qwen
cells, 48.070 s on ioi and 76.996 s on mcqa. the mixed shapes fight
the allocator once peak memory gets close to the card.

the mib leaderboard accepts mcqa on qwen2.5, gemma2 and llama3 only,
so gpt2 mcqa is measured here but is not part of the submission.

## where folding loses

folding holds the activations for every step in one backward pass, so
peak memory rises up to 2.9 times. when the rows outgrow the card,
windows pages into shared memory and the folded engine falls far
behind the reference. an early run at batch 20 with a 40 row cap
measured 13.2 s against 4.8 s for the reference on 20 pairs. that
run's file was overwritten later, so the number is not in this repo.
the automatic row cap exists to keep runs out of that regime. one cap
covers the whole run on purpose. a cap that changed per batch measured
about five times slower, because the allocation shapes kept changing.

## relevance patching

`src/ragpatch/relp.py` swaps plain gradients for lrp propagation
rules, after the relp paper (arxiv 2508.21258). layernorm scales are
held constant and gelu uses the identity rule. the paper also holds
attention patterns constant. that rule stays off here because it
broke the mlp correlation on gpt2 ioi. that choice was made on the
same validation set reported below, so these numbers are not held out.

`scripts/bench_relp.py` checks each method against exact activation
patching, one node at a time, for the 12 mlp outputs and 12 attention
outputs of gpt2. the exact target patches corrupt activations into
the clean run, because both estimators take their gradient at the
clean run. with only 12 nodes one large node can carry pearson by
itself, so the table also gives spearman and pearson with the largest
node removed.

gpt2 ioi, 100 examples.

| outputs | method | pearson | spearman | pearson without top node |
| --- | --- | --- | --- | --- |
| mlp | attribution patching | 0.160 | 0.713 | 0.960 |
| mlp | relevance patching | 0.997 | 0.881 | 0.949 |
| attention | attribution patching | 0.951 | 0.923 | 0.945 |
| attention | relevance patching | 0.904 | 0.881 | 0.872 |

the largest mlp node is mlp0, with an exact effect of 4.33 against at
most 0.24 for any other layer. plain gradients give it a small negative
score and relevance patching gets it right. that is the whole mlp
difference. with mlp0 removed the two methods are level, and plain
attribution patching is slightly better on attention outputs.

gpt2 mcqa, 100 examples, same protocol.

| outputs | method | pearson | spearman | pearson without top node |
| --- | --- | --- | --- | --- |
| mlp | attribution patching | -0.077 | 0.720 | 0.948 |
| mlp | relevance patching | -0.400 | 0.378 | 0.735 |
| attention | attribution patching | 0.992 | 0.874 | 0.986 |
| attention | relevance patching | 0.938 | 0.483 | 0.892 |

on mcqa relevance patching is worse on every column. both methods
miss mlp0 here, and relevance patching also orders the remaining
layers worse. so the mlp0 fix from ioi does not carry over to a
second task on the same model.


at batch size 20 on gpt2 ioi, relevance patching took 3.975 s with a
4.91 gb peak and the grouped reference took 16.927 s with 5.71 gb. this
compares two estimators, so it is not a speedup of eap ig. their edge
scores agree at cosine 0.900. on qwen2.5 ioi relevance patching took
23.360 s while the grouped reference took 624.706 s at 8.49 gb, at the
card limit, so that ratio says more about memory than about the method.

## limits

all of this is one laptop gpu. a card with more memory changes both
the row cap and how badly the reference suffers near the limit. the
speed claims are about scheduling. circuit quality equals eap ig by
construction. the relevance results cover two small models, 12 or 24
nodes per class, and one choice tuned on the reported cell.
