results

machine. rtx 5060 laptop gpu with 8 gb of vram. python 3.12. torch
2.11.0 with cuda 12.8. transformerlens 3.9.0 because the 4.x line
removed the hooked transformer class that mib and eap ig import.

method. each config runs in a fresh process through
scripts/run_bench_cell.py. one warmup pass over the cell, then one
timed pass. the primary cell ran three repeats per config and the
table below shows medians with every round kept in the json. other
cells are single timed runs. parity gets computed from the saved
score tensors. the json files under results/bench_work hold the per
config records and results/benchmark_*.json holds the joined cell
tables.

primary cell

gpt2 small, ioi, 100 train examples, batch size 5, five ig steps.
folding used the auto global row cap, which picked twenty five rows
from the longest prompt in the set. times are medians of three fresh
process repeats per config, except the sequential folded row, which
is the earlier single run at a forty row cap.

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 16.368 s | 2.32 gb | 1.00 |
| reference with grouping only | 14.707 s | 2.32 gb | 1.11 |
| folded, grouped batches | 12.380 s | 6.79 gb | 1.32 |
| folded, sequential batches | 107.450 s | 6.80 gb | 0.23 |

the grouping only row is the ablation that matters. grouping on the
reference alone buys 1.11 times. folding on top of grouping buys
another 1.19 times. the first single run headline of 2.16 times came
from a slow reference sample at 24.951 seconds. the median reference
time across repeats is 16.368 seconds, so the measured total speedup on
this cell is 1.32 times. round times for every config sit in the cell
json as spread.

parity for both folded configs against the reference scores. cosine
similarity 1.000002. largest absolute difference 2.4e-07. overlap of
the top one percent edges by absolute score is 1.000. the scores agree
to float noise. the speedup is scheduling only.

token accounting for the same cell. true tokens total 1735. sequential
batches pad that to 1980 tokens. grouped batches pad it to 1755.
grouping removes most padding waste. padding alone still does not
explain the grouped folded time. shape stability matters on this card
because grouped batches repeat similar shapes in descending order and
the caching allocator reuses blocks cleanly near the memory limit.
sequential batches jump between shapes with peak allocation close to
vram and the allocator spends its time splitting and retrying blocks.
folded sequential with a twenty row cap measured 46.943 s on the same
cell, still slower than the reference and still far behind grouped.

other cells

same settings. batch size five, five ig steps, 100 train examples,
fresh process per config. those cells are single timed runs. row caps
differ per cell because backward memory differs. gpt2 ioi median runs
used the auto global cap at twenty five rows. qwen2.5 ioi and gpt2
mcqa ran at ten rows. the engine now picks one global cap from card
size, model shape, and the longest prompt in the set. picking a
different cap per batch measured five fold slower on gpt2 ioi because
allocation shapes kept changing near the memory limit. a qwen grouped
run on the auto cap measured 28.699 s at 5.80 gb peak, against 28.629
s for the explicit ten row run.

qwen2.5 0.5b on ioi, ten row cap

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 34.273 s | 4.61 gb | 1.00 |
| folded, sequential batches | 48.070 s | 5.82 gb | 0.71 |
| folded, grouped batches | 28.629 s | 5.80 gb | 1.20 |

gpt2 small on mcqa, ten row cap

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 25.307 s | 2.92 gb | 1.00 |
| folded, sequential batches | 22.631 s | 4.74 gb | 1.12 |
| folded, grouped batches | 21.564 s | 4.74 gb | 1.17 |

qwen2.5 on mcqa, auto row cap

| config | wall time | peak vram | speedup |
| --- | --- | --- | --- |
| reference | 52.924 s | 5.22 gb | 1.00 |
| folded, sequential batches | 76.996 s | 5.34 gb | 0.69 |
| folded, grouped batches | 48.355 s | 5.34 gb | 1.09 |

this cell exists for a validity reason. the mib leaderboard validator
only accepts mcqa on qwen2.5, gemma2, or llama3. mcqa on gpt2 is not
a valid pair, so the gpt2 mcqa circuit above cannot count toward an
entry on its own. the upload script filters to the valid pairs. those
are ioi on gpt2, ioi on qwen2.5, and mcqa on qwen2.5.

parity on gpt2 cells is exact in fp32. largest absolute difference
under 6e-08 on mcqa and 2.4e-07 on ioi. cosine similarity is 1.0 to
six decimal places and top one percent edge overlap is 1.000 on both
folded configs. qwen runs in bf16, so parity sits at bf16 rounding
scale. cosine similarity 0.99994, top one percent overlap 0.985, and
the largest absolute difference is 0.03125 which is one bf16 step at
the largest score magnitudes. relative l2 error is 0.019 on both
folded qwen configs. treat qwen scores as the same circuits up to
bf16 reduction order, not as bit exact.

token accounting on the other cells matches the ioi pattern. qwen
ioi pads 1965 tokens sequential against 1740 grouped on 1718 true
tokens. gpt2 mcqa pads 3500 sequential against 3330 grouped on 3322
true tokens. grouping removes most padding in both cases and buys
little wall time on mcqa because prompts there are long and fairly
uniform.

relevance patching attempt

src/ragpatch/relp.py implements the detach tricks from the relp paper
with one change found by ablation. layernorm scales detach through
hook_scale. gelu uses the identity rule through a wrapped activation.
attention pattern detach stays off by default because it destroyed
the mlp correlation in our validation. with pattern detach on, mlp
correlation came out at negative 0.626. without it, mlp correlation
lands at positive 0.974. the qk path carries the signal that later
heads read from early mlp outputs, and detaching patterns cuts it.

validation used exact patching as ground truth on gpt2 ioi with 100
examples at batch size 20. exact effects patch clean acts into a
corrupted run one node at a time. scores use the metric gradient, so
a perfect tracker correlates at positive one. scripts/bench_relp.py
holds the protocol and results/relp_validation_gpt2_ioi.json holds
the vectors. residual stream outputs stay out of the table because
patching the whole stream at any layer recovers the full metric at
every layer, which makes exact scores constant.

| class | attribution patching | relevance patching |
| --- | --- | --- |
| mlp outputs, 12 nodes | -0.024 | 0.974 |
| attention outputs, 12 nodes | 0.970 | 0.921 |

correction to the table above. two things in that protocol were off.
the exact target patched clean activations into the corrupted run,
which measures recovery. both estimators take their gradient at the
clean run, and the first order term there approximates the opposite
direction, the loss from patching corrupt activations into the clean
run. bench_relp.py now computes both targets and scores against the
noising one. the second problem is sample size. with twelve nodes,
one large node can carry pearson by itself, and mlp0 does exactly
that. its exact effect is 4.33 while the other eleven layers sit
between minus 0.12 and 0.24. the validation json now stores spearman
and pearson with the largest node dropped next to plain pearson.

gpt2 ioi against the noising target.

| class | method | pearson | spearman | pearson without top node |
| --- | --- | --- | --- | --- |
| mlp outputs | attribution | 0.160 | 0.713 | 0.960 |
| mlp outputs | relevance | 0.997 | 0.881 | 0.949 |
| attention outputs | attribution | 0.951 | 0.923 | 0.945 |
| attention outputs | relevance | 0.904 | 0.881 | 0.872 |

so the finding is narrower than the first table suggests. relevance
patching gets mlp0 right, where plain gradients give it a small
negative score. that one node is the largest effect in the model on
this task. with mlp0 removed the two methods are level on mlp
outputs, and attribution patching is a little better on attention
outputs. the pattern detach default was also chosen on this same
validation set, so the gpt2 ioi numbers are not held out.
results/diagrams/relp_layers_gpt2_ioi_*.png draws the per layer
scores against exact patching.

qwen2.5 on ioi moves the same way as gpt2. mlp correlation goes from
0.306 for attribution patching to 0.764 for relevance patching.
attention goes from 0.894 to 0.932. gpt2 on mcqa is mixed. attention
improves from 0.916 to 0.941 while mlp goes from negative 0.252 to
negative 0.479, so the variant loses on that cell under this
protocol.

edge timing at batch size 20 on gpt2 ioi. relevance patching
took 3.975 seconds at 4.91 gb peak. the grouped reference took
16.927 seconds at 5.71 gb peak. that is 4.26 times from one backward
pass instead of five step passes, plus hooks firing once per batch
instead of five times. both numbers are single timed runs in fresh
processes after one warmup. at batch size 5 relevance patching took
15.590 seconds against a 12.380 second folded grouped median, so the
win needs the larger batch where launch overhead stops dominating.
edge scores from relevance patching sit at cosine 0.900 against the
eap ig reference scores with top one percent overlap 0.734. that gap
is expected because the estimator itself changes.

qwen2.5 ioi at batch size 20 took 23.360 seconds for relevance
patching at 6.83 gb peak. the grouped reference took 624.706 seconds
at 8.49 gb peak on the same cell. that reference run collapsed near
the memory limit, with later batches taking over a hundred seconds
each, so the ratio mostly describes the operating point more than
the algorithm. relevance patching stayed inside the card at the same
batch size because one backward pass at rows twenty needs far less
activation memory than five step passes with hook state alive. edge
scores against the grouped reference land at cosine 0.776 on qwen,
lower than gpt2 at 0.900, which fits bf16 accumulation order
sensitivity across different batch groupings.

where folding loses

at batch size 20 with five ig steps the folded rows hit one hundred
and backward activations spill past vram. one run at twenty examples
measured the reference at 4.785 s and folded grouped at 13.229 s. the
chunk planner exists for this case. it caps rows so the engine falls
back toward the reference loop instead of paging shared memory. a
bigger card can raise the cap. this card cannot.

two bugs came out of the first parity runs and both are fixed in the
engine. averaging the metric over folded rows weighted ig steps by
chunk size, so the last chunk counted double. the engine now sums
per row scores and divides by the batch size alone, which matches the
reference loop scale per step. the second was a default row cap of
steps times batch size, which put a hundred rows into backward on an
8 gb card. the cap now comes from the auto rule over the longest
prompt in the set, applied once for the whole run.

what to take from this

the reference loop is launch bound at small batch sizes. five ig steps
at batch five means dozens of tiny passes. folding removes most of
those launches and grouped batches keep the allocator calm at high
memory pressure. peak vram roughly triples. on cards with more room
the row cap can go up and the folded path should pull further ahead.
on this card the supported claim is much smaller than the first single
run suggested. medians give 1.32 times on the primary cell and
grouping alone accounts for 1.11 times of that. folding on top
accounts for the rest. the other cells give 1.20, 1.17, and 1.09
times at lower row caps, which is the same trade with the memory
volume turned up. exact parity still holds on the gpt2 cells, with
the memory cost printed next to every speedup.
