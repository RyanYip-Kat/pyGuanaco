#!/usr/bin/env python3
"""Build the C++ chromVAR deviations extension in-place.

Run from this directory::

    python setup.py build_ext --inplace
"""

import os

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

HERE = os.path.dirname(os.path.abspath(__file__))

ext = Extension(
    name="_deviations_cy",
    sources=[
        os.path.join(HERE, "_deviations_cy.pyx"),
        os.path.join(HERE, "deviations_cpp.cpp"),
    ],
    language="c++",
    include_dirs=[numpy.get_include(), HERE],
    extra_compile_args=["-O3", "-std=c++11"],
)

setup(
    name="pyguanaco-devscan",
    ext_modules=cythonize([ext], language_level=3),
    script_args=["build_ext", "--inplace"],
)
