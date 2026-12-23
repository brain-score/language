import importlib
import sys

import pytest


@pytest.fixture
def forget_modules(monkeypatch):
    """
    Remove modules so that a test imports them again, and undo that import at the end of the test.
    `monkeypatch.delitem(..., raising=False)` alone records nothing for a module that is not loaded yet: the module of
    the test then stays, and a later import of the plugin does not run its registrations again.
    """

    def forget(*names):
        for name in names:
            monkeypatch.setitem(sys.modules, name, None)  # records the module, or that there is none
            monkeypatch.delitem(sys.modules, name)
        for name in names:
            parent, _, child = name.rpartition('.')
            if parent not in names:  # a package also keeps its submodule as an attribute
                monkeypatch.setattr(importlib.import_module(parent), child, None, raising=False)

    return forget
