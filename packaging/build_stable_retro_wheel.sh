#!/usr/bin/env bash
# Cross-compile a Windows (win_amd64, CPython 3.11) wheel of stable-retro on Linux with MinGW.
# stable-retro publishes no Windows wheels, and its own Windows build is this same MinGW cross-compile.
#   sudo apt-get install g++-mingw-w64-x86-64 libz-mingw-w64-dev mingw-w64-tools pkg-config cmake unzip
#   packaging/build_stable_retro_wheel.sh [version] [outdir]
set -euo pipefail
VER=${1:-1.0.2}
OUT=$(realpath -m "${2:-dist-wheels}")
PY=3.11.9            # last 3.11 release with Windows binaries
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
MINGW=/usr/x86_64-w64-mingw32
PYINC=$WORK/pyinc
PYLIB=$WORK/libpython311.a

# Windows CPython headers + an import library MinGW can link against (from the official NuGet package).
curl -sSfL -o "$WORK/python.zip" "https://api.nuget.org/v3-flatcontainer/python/$PY/python.$PY.nupkg"
unzip -q "$WORK/python.zip" -d "$WORK/python"
cp -r "$WORK/python/tools/include" "$PYINC"
(cd "$WORK" && gendef "$WORK/python/tools/python311.dll" >/dev/null 2>&1 && \
  x86_64-w64-mingw32-dlltool --as-flags=--64 -m i386:x86-64 -k --output-lib "$PYLIB" --input-def python311.def)

git clone -q --depth 1 --branch "v$VER" --recurse-submodules https://github.com/Farama-Foundation/stable-retro.git "$WORK/sr"
cd "$WORK/sr"
# CMake picks suffixes before the toolchain applies, so set the Windows ones explicitly.
export STABLE_RETRO_CMAKE_ARGS="-DCMAKE_TOOLCHAIN_FILE=$HERE/mingw-win64.cmake -DBUILD_MANYLINUX=ON \
  -DPYEXT_SUFFIX=.pyd -DDYNLIB_SUFFIX=.dll -DPython_INCLUDE_DIR=$PYINC -DPython_INCLUDE_DIRS=$PYINC \
  -DPython_LIBRARY=$PYLIB"
# Several cores link libwinpthread-1.dll: ship it beside them (src/env/retro_backend.py puts that folder on PATH).
cp /usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll stable_retro/cores/
sed -i 's|"cores/\*_libretro\*",|"cores/*_libretro*", "cores/libwinpthread-1.dll",|' setup.py
grep -q libwinpthread setup.py
python -m pip install -q -U setuptools wheel
python setup.py -q bdist_wheel --plat-name win_amd64 --python-tag cp311 -d "$WORK/wheel"
# Tag the wheel cp311-cp311-win_amd64 whatever Python ran the build.
python -m wheel tags --python-tag cp311 --abi-tag cp311 --platform-tag win_amd64 --remove "$WORK"/wheel/*.whl
# Strip debug symbols (roughly halves the wheel).
(cd "$WORK/wheel" && python -m wheel unpack -d un ./*.whl && rm ./*.whl && \
  find un \( -name '*.dll' -o -name '*.pyd' \) -exec x86_64-w64-mingw32-strip --strip-unneeded {} + && \
  python -m wheel pack -d . un/*)
mkdir -p "$OUT" && cp "$WORK"/wheel/*.whl "$OUT"/
ls -la "$OUT"
