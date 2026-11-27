"""The dh--lorentz--toolkit command line."""

import argparse

import lorentz_toolkit


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dh--lorentz--toolkit", description=lorentz_toolkit.__doc__)
    p.add_argument("--version", action="version", version=lorentz_toolkit.__version__)
    return p


def main(argv: list[str] | None = None) -> int:
    parser().parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
