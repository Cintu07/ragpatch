# ragpatch

eap ig edge attribution for the mib circuit benchmark, 4.6 to 11.2 times faster than the reference on gpt2 and qwen2.5, with the same edge scores. on a tiny model in float64 it matches the reference loop to one part in a billion. everything here ran on one 8 gb laptop gpu.

![every engine on gpt2 ioi](results/diagrams/speedup_light.png)

## use it

```python
import ragpatch

# same arguments as eap.attribute.attribute, EAP-IG-inputs with patching
ragpatch.attribute(model, graph, dataloader, metric, "EAP-IG-inputs", ig_steps=5)
graph.to_json("importances.json")
```

`model` is the hooked transformer the mib code loads, with `use_split_qkv_input`, `use_attn_result` and `use_hook_mlp_in` turned on as eap ig needs them. the engine switches what it needs for the run and puts every flag back afterwards. each example keeps the weight its dataloader batch gives it in the reference, so the scores match for any batching.

## why the reference is slow

eap ig scores an edge as the activation difference of its source node times the gradient at its destination, summed over interpolation steps. on gpt2 ioi the reference runs 140 small passes, two capture passes and five interpolation passes for each batch of five, and scores edges inside 49 backward hooks in each pass. on this card the time follows the number of passes far more than their size, so the way to go faster is fewer, bigger passes, and memory is what stops that. the mib setup has transformerlens copy the residual stream for every attention head, and each head's output is built through a temporary 64 times its size. running all five steps of just five examples in one pass already needs 6.5 gb.

## what changed

every change keeps the math the same. the tests check each one against the reference.

1. **deferred scoring.** the activation difference is the same at every ig step, so the sum over steps of difference times gradient equals the difference times the summed gradient. the hooks only add gradients into a buffer, and one contraction after the backward pass scores every edge.
2. **fused attention output.** transformerlens builds each head's output as a broadcast multiply that is 64 times the size of its answer on gpt2. the engine runs attention through its fused projection and rebuilds the per head outputs from `hook_z` with one einsum where the activation difference needs them.
3. **lean qkv inputs.** the gradient at a head's own copy of the residual equals the folded norm's backward applied to the query gradient times that head's weights. the engine computes that in closed form in the hook, so the forward pass never makes the 12 copies per layer for each of q, k and v.
4. **frozen weights.** transformerlens loads every weight with gradients on and eap ig leaves them on, so each backward pass also builds weight gradients nobody reads.
5. **last token logits.** the mib metrics read one position per row, so the unembedding runs only there. on qwen2.5 the full logits tensor is 151936 wide.
6. **passes sized from free memory.** a probe pass on the four longest prompts measures bytes per token, and the rest are packed by length to 80 percent of free memory, in passes of about equal token count.

measured one at a time on gpt2 ioi, the first change takes the reference from 28.8 s to 10.8 s. that step also runs the five ig steps in one backward pass, as the older folded engine did. the fused attention output takes it to 8.6 s. the next three leave the time about flat at five examples per pass but bring peak memory down to 1.7 gb. the sixth spends that memory on passes of 21 to 26 examples, and the time drops to 2.5 s.

![where the speed comes from](results/diagrams/steps_light.png)

## results

100 mib train examples, five ig steps, reference batch size 5, on an rtx 5060 laptop gpu with 8 gb in its performance mode. during the gpt2 ioi runs the gpu held a median of 2.8 ghz at 75 w. every number is the median of three repeats, each engine in a fresh process, with the engines interleaved inside each repeat.

| model | task | reference | folded engine | deferred engine | speedup | speedup, throttled night | peak vram, reference / deferred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2 small | ioi | 28.99 s | 13.89 s | 2.60 s | 11.2x | 14.3x | 2.3 / 3.9 gb |
| gpt2 small | mcqa | 27.85 s | 22.86 s | 4.08 s | 6.8x | 8.9x | 2.9 / 4.7 gb |
| qwen2.5 0.5b | ioi | 76.03 s | 48.86 s | 9.61 s | 7.9x | 8.0x | 4.6 / 4.7 gb |
| qwen2.5 0.5b | mcqa | 72.34 s | 72.21 s | 15.79 s | 4.6x | 5.1x | 5.2 / 5.1 gb |

![reference, folded and deferred on every cell](results/diagrams/cells_light.png)

timings on this laptop move with its power state, and the ratio moves with them. on a night it throttled, with the gpu memory clock seen at 405 mhz under load, the reference on gpt2 ioi took 53.0 s against 29.0 s here, while the deferred engine took 3.72 s against 2.60 s. the reference loses more to throttling, so every speedup was larger that night, 5.1 to 14.3x. the column above keeps those numbers next to the ones quoted here. one earlier session ran the reference faster still, 16.4 s on gpt2 ioi, before the deferred engine existed, so its ratio in that state is unknown and may be smaller. tables, rounds and parity numbers for every config are in [docs/results.md](docs/results.md).

the same engine as a one page systems sheet, after a 1969 operations handbook. [diagrams/handbook](diagrams/handbook) builds the pdf.

![deferred attribution engine systems sheet](diagrams/handbook/ragpatch-3.0.png)

## correctness

`tests/test_deferred.py` builds two tiny random transformers in float64, one shaped like gpt2 and one like qwen2.5 with rmsnorm, grouped query attention and rotary embeddings, and checks every edge score against the eap ig reference loop to a relative tolerance of 1e-9. it covers each layout, fixed and automatic passes, ig steps split across chunks, each switch off, and the drop in `attribute` with uneven batches. other tests check the closed form norm backward against autograd and the pass planner against random inputs. on the real models the fp32 gpt2 cells match the reference to 2.4e-07. qwen2.5 runs in bf16, where no two engines agree exactly, so `scripts/check_bf16.py` scores both against an fp32 run of the same sum. bf16 costs the reference 4.6 and 7.4 percent of the scores on the two qwen tasks and the deferred engine 4.2 and 6.2 percent.

## run it

```powershell
python -m pytest tests -q
python scripts/run_bench_cell.py --model gpt2 --task ioi --repeats 3 --configs reference,folded_grouped,deferred --out-dir results/v3
python scripts/ablate_deferred.py --model gpt2 --task ioi --repeats 3
python diagrams/render.py
```

[docs/env_setup.md](docs/env_setup.md) covers the python 3.12 venv, the cuda 12.8 torch build and the two reference repos cloned into `third_party`.

## layout

1. `src/ragpatch/deferred.py` is the engine and the drop in `attribute`.
2. `src/ragpatch/mib_engine.py` holds the earlier folded engine and a relevance patching variant, `src/ragpatch/relp.py` its propagation rules.
3. `src/ragpatch/batching.py`, `ig.py` and `scoring.py` hold length grouping, step folding and the scoring parity helpers.
4. `scripts/run_bench_cell.py` times engines in fresh processes, `scripts/ablate_deferred.py` measures each change, `scripts/bench_relp.py` checks relevance patching against exact patching.
5. `diagrams/render.py` draws the charts from `results`, `diagrams/handbook` holds the systems sheets.

## status

### done

1. the deferred engine. it matches the reference to float rounding on the fp32 cells, lands closer than the reference to an fp32 run on the bf16 cells, and matches within 1e-9 in float64 on tiny models
2. benchmarks on four model and task cells with three repeats each, plus a step by step ablation
3. relevance patching checked against exact patching on three cells. it gets mlp0 right on both ioi cells, is worse than plain gradients on gpt2 mcqa, and is ahead on attention outputs only on qwen2.5 ioi
4. circuits for the three valid leaderboard pairs on huggingface, submitted to the mib queue under the method name ragpatch

### open

1. the leaderboard result. the request and result repos are private and the entry has not shown up on the public board
2. a bigger card. llama3 8b does not fit on this one at all and gemma2 is untested
3. other eap variants. the engine covers EAP-IG-inputs with patching, and the other methods still run on the reference code

## limits

this is a speed result. the circuits equal eap ig by construction, so quality claims stop at parity, and speed claims stop at the rtx 5060 laptop they were measured on.

## references

the benchmark paper is arxiv 2504.13151 and the relevance patching paper is arxiv 2508.21258. the reference code is the mib circuit track repo by hannamw and the eap ig repo next to it. the license is apache 2.0, the same as the reference code this builds on.
