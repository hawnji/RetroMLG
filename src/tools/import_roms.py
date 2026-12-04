"""Import your own ROMs into Stable-Retro: python -m src.tools.import_roms roms/

Files are matched by SHA-1 against Stable-Retro's integration data; unknown ROMs are skipped.
"""
import sys


def main(argv=None):
    from src.env.retro_backend import _retro
    _retro()
    from stable_retro.scripts import import_path
    sys.argv = ["import"] + list(argv if argv is not None else sys.argv[1:] or ["roms"])
    import_path.main()


if __name__ == "__main__":
    main()
