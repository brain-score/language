"""The source files of language use no form that a supported version of Python, numpy or xarray removed or changed."""
import ast
import warnings
from pathlib import Path

import numpy as np
import pytest

import brainscore_language

ROOT = Path(brainscore_language.__file__).parent
# lm1b needs TensorFlow, which has an environment of its own
SOURCES = [path for path in sorted(ROOT.rglob('*.py')) if 'lm1b' not in path.relative_to(ROOT).parts]
REMOVED_FROM_NUMPY = {'infty', 'Inf', 'Infinity', 'NaN', 'NINF', 'PINF', 'float_', 'complex_', 'unicode_', 'string_',
                      'in1d', 'trapz', 'row_stack', 'product', 'cumproduct', 'alltrue', 'sometrue', 'asfarray', 'core'}


def _nodes(kind):
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, kind):
                yield f'{path.relative_to(ROOT)}:{node.lineno}', node


def test_source_compiles_without_warnings():
    found = []
    for path in sorted(ROOT.rglob('*.py')):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            compile(path.read_text(encoding='utf-8'), str(path), 'exec')
        found += [f'{path}:{warning.lineno}: {warning.message}' for warning in caught]
    assert not found, '\n'.join(found)


def test_no_removed_or_private_numpy_name():
    found = [place for place, node in _nodes(ast.Attribute)
             if isinstance(node.value, ast.Name) and node.value.id in ('np', 'numpy')
             and node.attr in REMOVED_FROM_NUMPY]
    found += [place for place, node in _nodes(ast.ImportFrom) if (node.module or '').startswith('numpy.core')]
    assert not found, found


def test_each_concat_states_its_arguments():
    """The defaults of `xr.concat` differ between the supported versions of xarray."""
    calls = [(place, {keyword.arg for keyword in node.keywords}) for place, node in _nodes(ast.Call)
             if ast.unparse(node.func) in ('xr.concat', 'xarray.concat')]
    assert calls
    missing = [place for place, names in calls if not {'coords', 'compat', 'join'} <= names]
    assert not missing, missing


@pytest.mark.skipif(int(np.__version__.split('.')[0]) >= 2, reason='numpy.core is private in numpy 2')
@pytest.mark.parametrize('layers', [['projection'] * 12, np.array(['h.0'] * 6 + ['transformer.h.11'] * 6)],
                         ids=['list', 'array'])
def test_char_add_equals_the_core_call(layers):
    from numpy.core import defchararray
    units = np.arange(12).astype(str)
    expected = defchararray.add(defchararray.add(layers, '--'), units)
    actual = np.char.add(np.char.add(layers, '--'), units)
    assert actual.dtype == expected.dtype
    assert actual.tolist() == expected.tolist() == [f'{layer}--{unit}' for unit, layer in enumerate(layers)]
