#!/bin/sh
# Install the reviewed local annotation/scoring environment on a GPU node.
set -eu

if ! command -v micromamba >/dev/null 2>&1; then
    mkdir -p "$HOME/bin" "$HOME/micromamba"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest |
        tar -xj -C "$HOME/micromamba" bin/micromamba
    ln -sf "$HOME/micromamba/bin/micromamba" "$HOME/bin/micromamba"
    export PATH="$HOME/bin:$PATH"
fi

ENV_PREFIX="${PLASMID_EVAL_ENV:-$HOME/envs/plasmid_eval}"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    micromamba create -y -p "$ENV_PREFIX" -c conda-forge -c bioconda python=3.10
fi
micromamba install -y -p "$ENV_PREFIX" -c conda-forge -c bioconda \
    plannotate=1.2.2 lightgbm=4.6.0 scikit-learn=1.7.2 'setuptools<70' \
    sourmash=4.3 minimap2=2.30 ncbi-amrfinderplus=4.2.7 \
    blast=2.17.0 prodigal=2.6.3 pandas=1.5.3 pyarrow=14.0.2 biopython=1.86 pip
micromamba run -p "$ENV_PREFIX" python -m pip install shap==0.49.1 'protobuf<3.21'
micromamba run -p "$ENV_PREFIX" amrfinder -u

micromamba run -p "$ENV_PREFIX" python -c 'import pandas, pyarrow, plannotate; print("pLannotate environment ready")'
micromamba run -p "$ENV_PREFIX" blastn -version
micromamba run -p "$ENV_PREFIX" prodigal -v
micromamba run -p "$ENV_PREFIX" amrfinder --version
