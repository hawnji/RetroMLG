# PyInstaller spec for RetroMLG.exe (one-folder build). Build from the repo root:
#     pyinstaller packaging/retromlg.spec --noconfirm
# configs/, roms/ and runs/ are not bundled: packaging/build_windows.ps1 puts them next to the exe.
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, ROOT)  # so collect_submodules("src") can import our package

datas, binaries = [], []
hidden = collect_submodules("src") + ["src.agents.train", "src.agents.play", "src.manual.manual_play",
                                      "src.tools.import_roms", "src.tools.graphs",
                                      "src.tools.video", "src.ui.selftest", "src.tools.find_rewards"]
# stable-retro's C extension (pybind11) imports numpy.core.multiarray by name: numpy 2 keeps it as a shim
# module that PyInstaller's static analysis cannot see.
hidden += collect_submodules("numpy.core")
# imageio_ffmpeg: its ffmpeg executable (binaries/ffmpeg-win-*.exe) is data that must be bundled too.
# tkinterdnd2: the tkdnd Tcl extension (drag and drop onto the launcher) is a data folder + DLL.
for pkg in ("stable_retro", "pygame", "stable_baselines3", "imageio_ffmpeg", "tkinterdnd2"):  # data files
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h

# launcher fonts (src/ui/theme.py loads them from next to the module)
datas += [(os.path.join(ROOT, "src", "ui", "fonts"), os.path.join("src", "ui", "fonts"))]

for dist in ("stable-baselines3", "gymnasium", "stable-retro", "torch", "numpy", "pygame", "imageio-ffmpeg"):
    datas += copy_metadata(dist)

a = Analysis(
    [os.path.join(ROOT, "packaging", "entry.py")],
    pathex=[ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    # TensorBoard is optional (progress.csv is always written); leaving it out saves ~100 MB.
    excludes=["tensorboard", "matplotlib", "IPython", "notebook", "pytest", "torch.utils.tensorboard"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RetroMLG", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="RetroMLG", upx=False)
