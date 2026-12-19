import spatial_trees


def test_package_metadata() -> None:
    assert isinstance(spatial_trees.__version__, str)
