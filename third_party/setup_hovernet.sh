#!/bin/bash
# Fetch HoVer-Net (Graham et al., 2019; MIT licence) at the commit used in the paper, apply the
# small numpy/scipy compatibility patch, and download the PanNuke "fast" checkpoint.
#   bash third_party/setup_hovernet.sh
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$D"
if [ ! -d hover_net ]; then
  git clone https://github.com/vqdang/hover_net.git
  git -C hover_net checkout 67e2ce5
  git -C hover_net apply "$D/hover_net_compat.patch"
fi
mkdir -p pretrained
if [ ! -f pretrained/hovernet_fast_pannuke_type_tf2pytorch.tar ]; then
  echo "Download hovernet_fast_pannuke_type_tf2pytorch.tar from the HoVer-Net README"
  echo "(https://github.com/vqdang/hover_net#data-format, 'Model Weights') into $D/pretrained/"
fi
