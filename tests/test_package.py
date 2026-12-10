from importlib.metadata import version

import pcbfield


def test_version_matches_the_installed_package():
    assert pcbfield.__version__ == version("pcbfield")
