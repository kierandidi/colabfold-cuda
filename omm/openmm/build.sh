#!/bin/bash
# omm's OpenMM plugin: omm/openmm/lib/libOmmPlugin.so, against the OpenMM in ENV (its include/ and lib/) with the CUDA
# toolkit in CUDA. Load it with omm_openmm.load() (Platform.loadPluginsFromDirectory on omm/openmm/lib).
#   omm/openmm/build.sh [ENV=$CONDA_PREFIX] [CUDA=<toolkit; default: the nvcc on the PATH's>] [ARCH=<sm_XX; default: this GPU's>]
set -e
cd "$(dirname "$0")"
ENV=${ENV:-$CONDA_PREFIX}; CUDA=${CUDA:-$(dirname "$(dirname "$(command -v nvcc)")")}; ARCH=${ARCH:-native}
[ -f "$ENV/include/openmm/cuda/CudaContext.h" ] || { echo "no OpenMM CUDA headers under ENV=$ENV" >&2; exit 1; }
LIB=$CUDA/targets/x86_64-linux/lib; [ -d "$LIB" ] || LIB=$CUDA/lib64
mkdir -p lib
SHEARS=; if grep -q scaleXY "$ENV/include/openmm/kernels.h"; then SHEARS=-DOMM_BAROSTAT_SHEARS; fi   # (OpenMM 8.6 on)
"$CUDA/bin/nvcc" $SHEARS -O3 -std=c++17 -arch=$ARCH -shared -Xcompiler -fPIC -Xcompiler -Wno-deprecated-declarations -I"$ENV/include" -o lib/libOmmPlugin.so OmmForce.cu \
    -L"$ENV/lib" -lOpenMM -lOpenMMCUDA -L"$LIB" -lcufft -Xlinker -rpath -Xlinker "$LIB" -Xlinker -rpath -Xlinker "$ENV/lib"
echo "built $(pwd)/lib/libOmmPlugin.so"
