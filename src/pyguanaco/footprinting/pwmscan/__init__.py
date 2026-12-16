"""C++ PWM scanner (Cython extension).

Fast sliding-window motif scanning of peak sequences. ``_scan_cy`` is the
compiled module; it is imported lazily from :mod:`pyguanaco.footprinting.motifs`
and falls back to a NumPy scanner when the extension has not been built.

Build once with::

    python -m pip install Cython
    cd src/pyguanaco/footprinting/pwmscan && python setup.py build_ext --inplace
"""
