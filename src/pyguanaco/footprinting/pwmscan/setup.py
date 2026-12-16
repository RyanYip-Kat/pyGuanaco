#!/usr/bin/env python3
"""Build the C++ PWM scanner Cython extension in-place.

Run from this directory::

    python setup.py build_ext --inplace

This compiles ``_scan_cy.cpython-*.so`` next to ``_scan_cy.pyx``, making the
fast PWM scanner importable as ``pyguanaco.footprinting.pwmscan._scan_cy``. The
build requires a C++11 compiler (g++) and Cython.
"""

import os

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

HERE = os.path.dirname(os.path.abspath(__file__))

ext = Extension(
    name="_scan_cy",
    sources=[
        os.path.join(HERE, "_scan_cy.pyx"),
        os.path.join(HERE, "scan_cpp.cpp"),
        os.path.join(HERE, "kmer_cpp.cpp"),
        os.path.join(HERE, "rowcor_cpp.cpp"),
    ],
    language="c++",
    include_dirs=[numpy.get_include(), HERE],
    extra_compile_args=["-O3", "-std=c++11"],
)

setup(
    name="pyguanaco-pwmscan",
    ext_modules=cythonize([ext], language_level=3),
    script_args=["build_ext", "--inplace"],
)
