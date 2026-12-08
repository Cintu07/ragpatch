# results

## setup

rtx 5060 laptop gpu with 8 gb of vram, python 3.12, torch 2.11.0 with
cuda 12.8, transformerlens 3.9.0. the 4.x line of transformerlens
removed the hooked transformer class that the mib and eap ig code
import, so the pin matters.

every engine runs in its own process through `scripts/run_bench_cell.py`,
with one warmup pass before the timed pass. each cell has three
repeats, and inside a repeat the engines run one after another, so a
change in the laptop's state lands on all of them. tables give the
median, and the json keeps every round. parity comes from the saved
score tensors of the first round.

this laptop does not hold one speed. the reference on gpt2 ioi took a
median of 16.4 s on 7 december, 53.0 s on the night of 8 december
while the laptop throttled, and 29.0 s on the morning of 8 december in
its performance mode, same code and same data. single timings from
different sessions are not comparable here, so only ratios of engines
run side by side are quoted, and the main tables come from performance
mode.

the 7 december session was the fastest seen for the reference, but the
deferred engine did not exist yet, so its ratio in that state is not
known. the folded engine gives a hint that it would be smaller. it was
1.32x faster than the reference on 7 december and 2.09x in performance
mode. what made 7 december faster is not known either.

## deferred engine

`src/ragpatch/deferred.py`, measured on 8 december with the laptop in
its performance mode. during the gpt2 ioi runs nvidia-smi logged a
median of 2797 mhz on the gpu and 75 w, with the memory clock at full
speed. files are in `results/fast`. the same cells from the night
before, when the gpu was throttled, are in `results/v3` and summarised
further down.

100 mib train examples per cell, five ig steps, reference batch size 5.
medians of three repeats.

| model | task | reference | folded engine | deferred engine | speedup | peak vram, reference / deferred |
| --- | --- | --- | --- | --- | --- | --- |
| gpt2 small | ioi | 28.99 s | 13.89 s | 2.60 s | 11.2x | 2.3 / 3.9 gb |
| gpt2 small | mcqa | 27.85 s | 22.86 s | 4.08 s | 6.8x | 2.9 / 4.7 gb |
| qwen2.5 0.5b | ioi | 76.03 s | 48.86 s | 9.61 s | 7.9x | 4.6 / 4.7 gb |
| qwen2.5 0.5b | mcqa | 72.34 s | 72.21 s | 15.79 s | 4.6x | 5.2 / 5.1 gb |

the rounds sit close together with one exception. one qwen2.5 ioi
reference round took 63.85 s against a median of 76.03 s. against that
round alone the speedup on that cell would be 6.6x. every other round
of every engine is within 9 percent of its median.

the gain shrinks as the number of passes grows. the automatic planner
used 5 passes on gpt2 ioi, 7 on gpt2 mcqa, 9 on qwen2.5 ioi and 15 on
qwen2.5 mcqa. mcqa prompts average 33 tokens against 17 for ioi, and
qwen2.5 costs about twice the memory per token of gpt2 (18.5 to 22.3
mb against 8.7 to 9.6 mb per padded token, all five ig steps
included), so fewer examples fit in one pass.

parity against the reference comes from the first round of each engine.

| model | task | largest score difference | cosine | top 1 percent overlap |
| --- | --- | --- | --- | --- |
| gpt2 small | ioi | 2.4e-07 | 1.000002 | 1.000 |
| gpt2 small | mcqa | 6.0e-08 | 1.000005 | 1.000 |
| qwen2.5 0.5b | ioi | 1.6e-02 | 0.99992 | 0.979 |
| qwen2.5 0.5b | mcqa | 7.9e-02 | 0.99845 | 0.946 |

gpt2 runs in fp32, and the two engines agree to float rounding. qwen2.5
runs in bf16 in the mib setup, where two correct engines that order
their arithmetic differently do not agree to more than bf16 allows.
`scripts/check_bf16.py` measures how much that is. it runs the
deferred engine on qwen2.5 in fp32, which matches the reference loop
to 1e-9 in the float64 tests, and scores every bf16 run against it.

| task | bf16 run | cosine to fp32 | relative l2 error | top 1 percent overlap |
| --- | --- | --- | --- | --- |
| ioi | reference | 0.99917 | 4.6 percent | 0.933 |
| ioi | folded engine | 0.99907 | 5.5 percent | 0.935 |
| ioi | deferred engine | 0.99923 | 4.2 percent | 0.936 |
| mcqa | reference | 0.99736 | 7.4 percent | 0.931 |
| mcqa | folded engine | 0.99745 | 7.4 percent | 0.930 |
| mcqa | deferred engine | 0.99815 | 6.2 percent | 0.936 |

bf16 costs every engine four to seven percent of the scores on qwen2.5,
and the deferred engine lands a little closer to the fp32 sum than the
reference does on both tasks. it keeps its gradient sums, its norm
backward and its final contraction in fp32, which probably accounts
for that. these runs come from the throttled night, which changes the
timing but not the arithmetic. the deferred rows use the current code,
which takes the interpolation coefficients in fp32 the way the
reference does. the earlier benchmark runs rounded them to bf16 and
scored 0.99921 and 0.99814 against fp32. files are
`results/v3/bf16_check_qwen2.5_*.json`.

### the throttled night

the same cells, engines and settings, run the night before while the
laptop throttled. nvidia-smi caught the gpu memory clock at 405 mhz
under full load with the software power cap flag set.

| model | task | reference | folded engine | deferred engine | speedup |
| --- | --- | --- | --- | --- | --- |
| gpt2 small | ioi | 53.03 s | 18.95 s | 3.72 s | 14.3x |
| gpt2 small | mcqa | 51.61 s | 33.73 s | 5.79 s | 8.9x |
| qwen2.5 0.5b | ioi | 134.82 s | 84.81 s | 16.95 s | 8.0x |
| qwen2.5 0.5b | mcqa | 131.80 s | 131.50 s | 25.59 s | 5.1x |

every engine is slower here, and the reference most of all. on gpt2
ioi it took 1.83 times as long as in performance mode while the
deferred engine took 1.43 times as long, so every speedup comes out
larger. the reference runs 140 small passes, and small passes seem to
suffer more from a throttled card. this repo quotes the performance
mode numbers because both engines run at their best there.

### what each change buys

`scripts/ablate_deferred.py` adds one change at a time on gpt2 ioi,
three interleaved repeats, every variant in a fresh process, in
performance mode.

| step | what it changes | wall time | vs reference | peak vram | largest score difference |
| --- | --- | --- | --- | --- | --- |
| reference | eap ig as published, batch 5 | 28.78 s | 1.0x | 2.3 gb | |
| deferred scoring | gradients summed over ig steps, every edge scored by one contraction per pass | 10.77 s | 2.7x | 6.5 gb | 2.4e-07 |
| fused attention | attention output through its fused projection, head outputs from hook_z | 8.56 s | 3.4x | 4.3 gb | 1.2e-07 |
| lean qkv | no per head residual copies, head input gradients through the norm | 9.04 s | 3.2x | 2.8 gb | 2.4e-07 |
| frozen weights | no weight gradients | 8.54 s | 3.4x | 2.0 gb | 2.4e-07 |
| last token logits | unembedding at the one position the metric reads | 8.42 s | 3.4x | 1.7 gb | 2.4e-07 |
| auto passes | passes sized from free memory after a probe pass | 2.53 s | 11.4x | 3.9 gb | 2.4e-07 |

deferred scoring takes the reference from 28.8 s to 10.8 s. that row
also runs all five ig steps in one backward pass per five examples, the
way the folded engine does, so part of the gain is folding. the folded
engine, which folds the same way and scores inside the hooks, took
13.89 s in the cell runs that morning.

the fused attention output takes it to 8.6 s. the next three changes
keep five examples per pass and leave the time about flat, 8.4 s to
9.0 s, while peak memory falls from 4.3 gb to 1.7 gb. the last row
spends that memory. sized from free memory, the passes hold 21 to 26
examples after a probe of 4, five passes instead of twenty, and the
time drops to 2.5 s. on this card the time follows the number of
passes far more than their size, so the memory cuts matter because
they buy bigger passes.

the same ablation on the throttled night gave 51.0 s for the reference
and 3.8 s at the end, with the four memory changes flat in time there
too. its file is `results/v3/ablation_gpt2_ioi.json`.

### correctness

the engine changes how the sum is organised, never the sum. three
identities carry it.

1. the activation difference does not depend on the ig step, so the
   sum over steps and examples of difference times gradient equals the
   sum over examples of difference times the step summed gradient.
2. a head's output as transformerlens builds it, `(z * w).sum(-2)` over
   a broadcast, equals `einsum("bphd,hdm->bphm", z, w_o)`.
3. with split qkv inputs every head gets its own copy of the residual
   and the folded norm runs on each copy, so the gradient at head h's
   copy is the norm's input gradient applied to `grad_q_h @ w_q[h].T`.
   layernormpre and rmsnormpre have closed form input gradients that
   hold for any eps.

`tests/test_deferred.py` checks the norm backward against autograd and
the head output einsum against the broadcast. it also runs the
eap ig reference loop and the deferred engine on two random float64
transformers, gpt2 shaped and qwen2.5 shaped with rmsnorm, grouped
query attention, rotary embeddings and a gated mlp, and requires every
edge score to match within a relative 1e-9. the cases cover all three
layouts, fixed and automatic pass sizes, ig steps split across chunks,
each switch turned off, and `ragpatch.attribute` against
`eap.attribute.attribute` with batches of 1, 4, 2 and 3 examples.

## folded engine, 7 december

`attribute_eap_ig_folded` in `src/ragpatch/mib_engine.py`, the
engine before the deferred one. it folds the ig steps into the batch
axis so one backward pass covers all five, and keeps the reference's
scoring hooks. these numbers come from 7 december, in a session where
the reference ran 1.8 times faster than in performance mode and 3.2
times faster than on the throttled night, so compare ratios, not
seconds, with the tables above. the files are
`results/benchmark_*.json`.

gpt2 small on mib ioi, 100 train examples, batch size 5, five ig
steps, medians of three repeats.

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 16.368 s | 2.32 gb | 1.00 |
| reference, grouped batches | 14.707 s | 2.32 gb | 1.11 |
| folded, grouped batches | 12.380 s | 6.79 gb | 1.32 |

grouping by length bought 1.11 times on the reference that night and
nothing on 8 december, 53.03 s against 53.01 s. grouping cuts padding
from 1980 tokens to 1755 on 1735 true tokens, which is small, so its
effect on time depends on the allocator more than on the tokens.

the other three cells were single runs.

| model | task | reference | folded, grouped | speedup | peak vram, folded |
| --- | --- | --- | --- | --- | --- |
| qwen2.5 0.5b | ioi | 34.273 s | 28.629 s | 1.20 | 5.80 gb |
| gpt2 small | mcqa | 25.307 s | 21.564 s | 1.17 | 4.74 gb |
| qwen2.5 0.5b | mcqa | 52.924 s | 48.355 s | 1.09 | 5.34 gb |

folding without grouping was slower than the reference on both qwen
cells, 48.070 s on ioi and 76.996 s on mcqa. folding holds the
activations for every step in one backward pass, so peak memory rose
up to 2.9 times, and the mixed shapes fought the allocator near the
card limit. a row cap that changed per batch measured about five times
slower, because the allocation shapes kept changing.

the mib leaderboard accepts mcqa on qwen2.5, gemma2 and llama3 only,
so gpt2 mcqa is measured here but is not part of the submission.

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

qwen2.5 ioi, 100 examples, 24 nodes per class, exact patching at
batch 10. the first attempt at batch 20 ran out of memory near the end.

| outputs | method | pearson | spearman | pearson without top node |
| --- | --- | --- | --- | --- |
| mlp | attribution patching | 0.339 | 0.850 | 0.978 |
| mlp | relevance patching | 0.780 | 0.610 | 0.942 |
| attention | attribution patching | 0.844 | 0.757 | 0.916 |
| attention | relevance patching | 0.896 | 0.857 | 0.939 |

the mlp pattern from gpt2 ioi shows up again. mlp0 has an exact effect
of 10.13 against 2.38 for the next largest, mlp15. relevance patching gets it
right and plain gradients do not, and with mlp0 removed plain
gradients are ahead on mlp outputs. on attention outputs relevance
patching is ahead on all three measures, the first cell where that
happens. across three cells it is a mixed result, not a better
estimator.


at batch size 20 on gpt2 ioi, relevance patching took 3.975 s with a
4.91 gb peak and the grouped reference took 16.927 s with 5.71 gb. this
compares two estimators, so it is not a speedup of eap ig. their edge
scores agree at cosine 0.900. on qwen2.5 ioi relevance patching took
23.360 s while the grouped reference took 624.706 s at 8.49 gb, at the
card limit, so that ratio says more about memory than about the method.

## limits

all of this is one laptop gpu with 8 gb, and its speed moves with its
power state, which is why only side by side ratios are quoted. a card
with more memory fits bigger passes, so the deferred engine's gain
likely grows there, but that is untested. the speed claims are about
how the sum is organised. the circuits equal eap ig by construction,
which the float64 tests check, so circuit quality claims stop at
parity. the relevance results cover two small models, 12 or 24 nodes
per class, and one choice tuned on the reported cell.
