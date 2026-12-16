# nanoparquet

R and Python packages for reading and writing Parquet files. They share the C++
source code in `src/`: everything in the subdirectories of `src/` (e.g.
`src/lib/`) is independent of R, and it is used by both packages. The files
directly in `src/` are only for R.

## R: build & test

- Reload/recompile: `uncovr::reload()`
- Run tests: `uncovr::test()`

## Python: build & test

The package is in `python/nanoparquet`, its C++ code is in
`python/nanoparquet/_core`, the build is configured in `pyproject.toml` and
`setup.py`.

- Set up: `uv venv && uv pip install setuptools pybind11 --group test`
- Build, and rebuild after changing C++ code:
  `uv pip install --no-build-isolation -e .`
- Run tests: `.venv/bin/python -m pytest`

Run the tests of both packages after changing the shared code.
