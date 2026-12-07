gpu setup for this machine

the machine has an rtx 5060 with 8 gb of vram. it is a blackwell card
so it needs a recent cuda torch build. the python in the path right now
is 3.13 with a cpu only torch, which is fine for the tests and useless
for the baseline runs. make a fresh venv on python 3.12 and leave the
system python alone.

commands from the repo root in powershell

py -3.12 -m venv .venv
.\.venv\scripts\activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[mib,dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

the last line should print true and the card name. if it prints false
then the cuda wheel did not install and nothing else matters until
that gets fixed. reinstall step two and check again.

the mib code is already cloned under third_party. the mib repo has a
submodule that points at an ssh address and that fails on a fresh
windows box with a host key error. the https clones sitting in
third_party avoid the problem. the baseline script adds both folders
to sys.path on its own. you do not need to install the eap package.

refresh the clones later with git pull inside each folder.

first baseline runs

python scripts/run_baseline.py --model gpt2 --task ioi --method EAP-IG-inputs --num-examples 100 --batch-size 20
python scripts/run_baseline.py --model qwen2.5 --task ioi --method EAP-IG-inputs --num-examples 100 --batch-size 20

gpt2 small is about 124m parameters and qwen2.5 0.5b is about ten
times that. both fit in 8 gb. gemma2 2b needs bf16 and more care with
batch size. leave it for later.

the script writes results/baseline.json with the wall time and the
peak vram and it writes the circuit importances under
results/circuits_reference. keep those files. the folded version gets
compared against them.
