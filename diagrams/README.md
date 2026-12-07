diagrams

small render script for the charts used in the readme and in posts.
it reads the benchmark json files and the relp validation json files
from the results folder and writes png files back into that folder
under results/diagrams.

run it from the repo root with the venv python.

python diagrams/render.py

outputs are speedup_dark.png and speedup_light.png for wall time per
cell, relp_correlation_dark.png for exact patching correlations, and
pipeline_dark.png for a plain flow diagram of the two scoring paths.
dark fits social posts. light fits the github readme.
