"""C++ chromVAR deviations core (Cython extension).

``_deviations_cy`` is the compiled module implementing the corrected-deviation
/ z-score computation from ArchR's ``deviations_cpp``. Build once with::

    cd src/pyguanaco/footprinting/devscan && python setup.py build_ext --inplace
"""
