ragpatch

this repo tries to make edge attribution patching run faster on the mib
benchmark without changing the scores. the reference code lives in the
mib circuit track repo and it does the ig part with a python loop. each
step runs its own forward pass plus a backward pass to get the gradients
for that one step of the interpolation path. it also pads every
batch out to the longest example in that batch. both habits waste time.
small batches with mixed lengths hurt most.

the code here keeps the same math and changes how the work is grouped.
examples of similar length go in the same batch. ig steps get folded
into the batch axis so one forward pass plus one backward pass cover all
steps at once, no matter how many steps the run asks for. there are tests that compare the folded scores with the
loop scores on plain tensors. run them before you trust any timing.

running the tests

from the repo root in powershell it is just this.

python -m pytest tests -q

there are tests for the batching code and tests for the score parity.
they run on cpu and they finish in a few seconds. no model downloads.

running the real baseline

the gpu setup is in docs/env_setup.md. it makes a python 3.12 venv and
installs a cuda torch build for the rtx 5060 in this machine. after
that the baseline command looks like this.

python scripts/run_baseline.py --model gpt2 --task ioi --method EAP-IG-inputs --num-examples 100

the first targets are gpt2 small plus qwen2.5 0.5b because both fit in
8 gb of vram with room to spare. gemma2 2b comes later. the script times
the reference code as it ships today. it writes the numbers to the
results folder with the gpu name plus the torch version next to them. that
table is the baseline. every speedup claim after it is a ratio of two
measured runs on the same machine.

measured result on this machine

gpt2 small on ioi with 100 train examples, batch size 5, five ig steps.
the reference code took 24.951 seconds. the folded engine with grouped
batches took 11.567 seconds. that is a 2.16 times speedup at the same
scores. cosine similarity between the two score matrices is 1.0 to six
decimal places. the largest absolute difference is 2.4e-07. peak vram
went up from 2.3 gb to 6.8 gb. folding trades memory for launch overhead
and on an 8 gb card that trade has a limit. at batch size 20 the folded
version spills past vram and loses badly. two more cells ran at lower
row caps. qwen2.5 on ioi gave 1.20 times and gpt2 on mcqa gave 1.17
times at the same settings. the full tables are in docs/results.md.

what is in here

1. src/raggedpatch/batching.py groups examples by length. it counts
   padded tokens against true tokens.
2. src/raggedpatch/ig.py folds ig steps into a bigger batch and plans
   chunks so a small gpu does not run out of memory.
3. src/raggedpatch/scoring.py has the loop version and the folded
   version side by side for the parity check.
4. src/raggedpatch/bench.py times a function and records peak vram.
5. src/raggedpatch/mib_engine.py runs folded eap ig on real mib hooks
   with optional grouping by length.
6. scripts/run_baseline.py runs the cpu self test or times the real
   mib reference path.
7. scripts/run_bench_cell.py benchmarks one model and task pair with a
   fresh process per config. scripts/make_plot.py draws the bar chart
   from the cell json files.
8. docs/env_setup.md has the gpu setup steps and the exact commands.
9. docs/results.md has the measured tables. docs/launch.md lists what
   to publish once the numbers exist.

status

1. done. the core library and the cpu tests pass.
2. done. mib and the eap ig code are cloned under third_party.
3. done. the gpu baseline on this machine. it is in the results folder.
4. done. the folded path wired into the real model hooks. parity
   against the reference is exact to float noise on every cell run.
5. done. circuits saved in leaderboard layout under
   results/bench_circuits. uploading them to huggingface needs a token
   from the repo owner. that login is the one step left.
6. done. the writeup draft is docs/results.md.

two rules govern the work here. the folded scores have to match the
loop scores before any timing gets quoted. a result gets reported only
when the hardware plus the settings sit next to it in the same file.
where folding loses, mostly at very small batch sizes, the notes say so.

the mib paper is arxiv 2504.13151. the reference code is the mib
circuit track repo by hannamw with the eap ig repo next to it. this
repo uses apache 2.0 too, since the reference code does.
