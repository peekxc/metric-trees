import metric_trees


def test_package_metadata() -> None:
    assert isinstance(metric_trees.__version__, str)
