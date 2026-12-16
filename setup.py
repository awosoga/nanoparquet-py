import re
import sys
from pathlib import Path

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension
from setuptools import setup

ParallelCompile("NANOPARQUET_BUILD_JOBS", default=0).install()


def shared_sources():
    """The C++ code shared with the R package.

    The list comes from the Makefile of the R package. Everything that is in
    a subdirectory of `src` is independent of R.
    """
    makevars = Path("src/Makevars.in").read_text()
    objects = re.search(r"^OBJECTS=((?:.*\\\n)*.*)", makevars, re.M)[1]
    sources = []
    for obj in re.findall(r"(\S+/\S+)\.o\b", objects):
        path = next(
            p
            for p in (Path("src") / f"{obj}.cpp", Path("src") / f"{obj}.cc")
            if p.exists()
        )
        sources.append(path.as_posix())
    return sources


core = Path("python/nanoparquet/_core")

macros = []
if sys.platform == "win32":
    macros = [
        # windows.h has macros for min() and max()
        ("NOMINMAX", None),
        ("WIN32_LEAN_AND_MEAN", None),
        ("THRIFT_STATIC_DEFINE", None),
        # same as in `configure`
        ("__THRIFT_BYTE_ORDER", "1"),
        ("__THRIFT_LITTLE_ENDIAN", "1"),
        ("__THRIFT_BIG_ENDIAN", "2"),
    ]

setup(
    ext_modules=[
        Pybind11Extension(
            "nanoparquet._native",
            sorted(p.as_posix() for p in core.glob("*.cpp")) + shared_sources(),
            include_dirs=[
                core.as_posix(),
                "src",
                "src/thrift",
                "src/zstd/include",
            ],
            depends=sorted(
                p.as_posix()
                for p in [*core.glob("*.h"), *Path("src/lib").glob("*.h")]
            ),
            define_macros=macros,
            cxx_std=17,
        )
    ],
)
