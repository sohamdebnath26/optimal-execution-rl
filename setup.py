import os
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

args = ["-O3"]
if os.environ.get("OER_NATIVE"):
    args.append("-march=native")
ext = Pybind11Extension("oer._oer", ["src/bindings.cpp"], cxx_std=17, extra_compile_args=args,
                       depends=["src/lob.hpp", "src/sim.hpp", "src/env.hpp"])
setup(name="oer", version="0.1.0", packages=["oer"], ext_modules=[ext], cmdclass={"build_ext": build_ext})
