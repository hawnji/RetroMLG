"""Install just the emulator from a trusted RetroMLG Windows release into a fresh venv."""
import sys
import sysconfig
from pathlib import Path
from zipfile import ZipFile


def install(archive):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or sysconfig.get_platform() != "win-amd64":
        raise SystemExit("Use Windows x64 Python 3.11.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Use a virtual environment.")
    target = Path(sysconfig.get_path("platlib"))
    if (target / "stable_retro").exists():
        raise SystemExit("Stable-Retro already exists. Use a fresh environment to avoid overwriting ROMs.")
    prefix = "RetroMLG/_internal/"
    with ZipFile(archive) as bundle:
        for required in ("python311.dll", "stable_retro/_retro.pyd", "stable_retro-1.0.2.dist-info/METADATA"):
            if prefix + required not in bundle.namelist():
                raise SystemExit("Expected a RetroMLG Windows release with Python 3.11 and Stable-Retro 1.0.2.")
        for entry in bundle.infolist():
            if entry.filename.startswith((prefix + "stable_retro/", prefix + "stable_retro-1.0.2.dist-info/")):
                entry.filename = entry.filename[len(prefix):]
                bundle.extract(entry, target)
    import stable_retro
    print("Installed", stable_retro.__file__)


if __name__ == "__main__":
    install(sys.argv[1])
