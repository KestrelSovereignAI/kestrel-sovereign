"""Compare installed Core package bytes with the approved wheel in an image."""

from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import sys
from zipfile import ZipFile


def main():
    installed = distribution("kestrel-sovereign")
    with ZipFile(sys.argv[1]) as wheel:
        package = {name for name in wheel.namelist() if name.startswith("kestrel_sovereign/")}
        metadata, = (name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
        if not package or not installed.files:
            raise ValueError("Core wheel or installed package inventory is missing")
        root = Path(installed.locate_file("kestrel_sovereign")).resolve(strict=True)
        spec = find_spec("kestrel_sovereign")
        if (spec is None or not spec.origin
                or Path(spec.origin).resolve() != root / "__init__.py"
                or list(spec.submodule_search_locations or ()) != [str(root)]):
            raise ValueError("Python will not load the approved Core package")
        installed_package = {
            path.relative_to(root.parent).as_posix() for path in root.rglob("*") if path.is_file()
        }
        if installed_package != package:
            raise ValueError("Core installed package inventory differs from approved wheel")
        for name in package | {metadata}:
            if installed.locate_file(name).read_bytes() != wheel.read(name):
                raise ValueError(f"Core installed package differs from approved wheel at {name}")


if __name__ == "__main__":
    main()
