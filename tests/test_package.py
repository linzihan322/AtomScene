from importlib.metadata import version

import atomscene


def test_installed_package():
    assert version(atomscene.__name__)
