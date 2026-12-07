# setup

the numbers in this repo come from windows 11 on an rtx 5060 laptop
gpu, a blackwell card that needs a cuda 12.8 torch build. python 3.12
has the widest wheel support for that build. linux works with the same
steps minus the powershell syntax.

## environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[mib,dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

the last line should print true. if it prints false, the cuda wheel
did not install, and every gpu script will fail until it does. most
tests run on cpu. the reference comparisons in tests/test_deferred.py
compare the deferred engine with the eap ig reference on two tiny
random models, and the reference allocates on cuda, so those skip
without a gpu or without the reference code below.

measured with torch 2.11.0+cu128, transformers 5.23.0 and
transformerlens 3.9.0. the mib extra pins transformerlens to 3.9.0
because 4.0 removed the hooked transformer class that the reference
code imports.

## reference code

the scripts import the mib circuit track and eap ig code from
`third_party`, which git ignores. clone both over https. the mib repo
lists eap ig as a submodule with an ssh url, which fails on machines
without a github ssh key, so clone it directly instead.

```powershell
git clone https://github.com/hannamw/MIB-circuit-track third_party/MIB-circuit-track
git clone https://github.com/hannamw/EAP-IG third_party/EAP-IG
git -C third_party/MIB-circuit-track checkout b759df34433c9e31043ba9e02908ce0bf20e894f
git -C third_party/EAP-IG checkout e24bafd3d22af2c59ac5a83e0a6581b89b5c05dd
```

those are the commits the results were measured against. the scripts
add both folders to `sys.path` themselves, so neither needs installing.

## first runs

```powershell
python scripts/run_baseline.py --model gpt2 --task ioi --method EAP-IG-inputs --num-examples 100
python scripts/run_bench_cell.py --model gpt2 --task ioi --num-examples 100 --batch-size 5 --ig-steps 5 --repeats 3
```

the first run downloads gpt2 small and the mib ioi dataset from the
hugging face hub. gpt2 small and qwen2.5 0.5b both fit in 8 gb. the
benchmark driver writes its per config files to `results/bench_work`
and the joined cell to `results/benchmark_gpt2_ioi.json`.
