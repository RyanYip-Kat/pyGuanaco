def test_public_version_is_exposed():
    import pyguanaco

    assert pyguanaco.__version__ == "0.1.0"
