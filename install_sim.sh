#!/usr/bin/env bash
# Run separately from the model Python. Reuse a healthy 0.2.4 environment if already installed.
set -euo pipefail
umask 077
base="${1:?Usage: bash install_sim.sh /absolute/path/to/sim-install}"
[[ "$base" = /* ]] && [[ ! -e "$base" ]] || { echo 'Choose a new absolute path'; exit 2; }
command -v conda >/dev/null
command -v git >/dev/null
mkdir -p "$base"
sim="$base/robotwin"
repo="$base/habitat-lab"
unset PYTHONPATH PYTHONHOME LD_PRELOAD
git clone -q --branch v0.2.4 --depth 1 https://github.com/facebookresearch/habitat-lab.git "$repo"
[[ "$(git -C "$repo" rev-parse HEAD)" == 1639e1ae732ba1e84199a1a04b79c7243c3f8586 ]]
conda create -y -p "$sim" --override-channels -c conda-forge -c aihabitat \
    python=3.9 numpy=1.26.1 'habitat-sim=0.2.4=py3.9_headless_bullet_linux_f179b584bcd713c5a2a998132211e2cae881d6d1' withbullet headless pip
py="$sim/bin/python"
export LD_LIBRARY_PATH="$sim/lib:${LD_LIBRARY_PATH:-}"
"$py" -m pip install 'pip<25' 'setuptools==65.5.1' 'wheel<0.46'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.1.2
"$py" -m pip install --no-build-isolation -e "$repo/habitat-lab" \
    numpy==1.26.1 gym==0.22.0 hydra-core==1.3.2 omegaconf==2.3.0 \
    numpy-quaternion==2023.0.4 Pillow==11.2.1 numba==0.60.0 scipy==1.13.1 \
    opencv-python==4.11.0.86 attrs==25.3.0 imageio==2.37.2 imageio-ffmpeg==0.6.0
"$py" -B -c 'import habitat,habitat_sim,torch,numpy; from importlib.metadata import version; print(version("habitat-lab"),version("habitat-sim"), torch.__version__,numpy.__version__)'
printf 'export NAV2_SIM_PYTHON=%q\nexport NAV2_SIM_LD_LIBRARY_PATH=%q\nexport NAV2_SIM_PYTHONPATH=%q\n' \
    "$py" "$sim/lib" "$repo/habitat-lab" > "$base/use-sim.sh"
echo "In your training environment, source $base/use-sim.sh"
