"""Compare installed Core package bytes with the approved wheel in an image."""

from importlib.metadata import distribution
import sys
from zipfile import ZipFile


def main():
    installed = distribution("kestrel-sovereign")
    with ZipFile(sys.argv[1]) as wheel:
        package = {name for name in wheel.namelist() if name.startswith("kestrel_sovereign/")}
        metadata, = (name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
        if not package or not installed.files:
            raise ValueError("Core wheel or installed package inventory is missing")
        installed_package = {
            str(path) for path in installed.files if str(path).startswith("kestrel_sovereign/")
            and "__pycache__" not in path.parts
        }
        if installed_package != package:
            raise ValueError("Core installed package inventory differs from approved wheel")
        for name in package | {metadata}:
            if installed.locate_file(name).read_bytes() != wheel.read(name):
                raise ValueError(f"Core installed package differs from approved wheel at {name}")


if __name__ == "__main__":
    main()
