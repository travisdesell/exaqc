# download and install uv:

curl -LsSf https://astral.sh/uv/install.sh | sh

# install python 3.12 with UV

uv python install 3.12

# load MPI version:

spack load openmpi /ttqroyz

# create venv:

cd exaqc

python3.12 -m venv ~/envs/exaqc

source ~/envs/exaqc/bin/activate

# install mpi4py linked to the loaded openmpi:

python3 -m pip install --no-cache-dir --no-binary=mpi4py mpi4py

# install the rest of the dependencies

python3 -m pip install -e .

# Tigris CPU partition: replace any CUDA torch with a CPU wheel. A CUDA build
# calls cuInit on import/autograd and can segfault on CPU-only nodes.
# Do this on an aarch64 Tigris login/compute shell (not an x86 submit host).

python3 -m pip uninstall -y torch torchvision torchaudio || true
python3 -m pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# verify (should print a version with +cpu, and cuda False / None):
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

# fix munge/PMIX error, make sure this is in the submission scripts too

export PMIX_MCA_psec="^munge"

# Do not put `spack load openmpi ...` in ~/.bashrc. Slurm jobs use login shells
# and also inherit the submit environment; a second `spack load` then fails.
# Load openmpi only in the shell where you build mpi4py, or let the job script
# load /ttqroyz itself.
