"""Text coordinates give the same result with the text dtype of pandas 2 (object) and of pandas 3 (str)."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_language.utils.xarray import fix_xr_dtypes

STR = pd.StringDtype(na_value=np.nan)  # the text dtype of pandas 3


def _assembly(text):
    assembly = xr.DataArray(np.arange(6.).reshape(3, 2), dims=['presentation', 'neuroid'], coords={
        'stimulus': ('presentation', np.array(['a', 'bc', 'd'], dtype=object), {'unit': 'sentence'}),
        'part_number': ('presentation', [0, 1, 2])})
    if text == 'str':  # a later xarray can hold the array of a pandas text column without a conversion
        assembly.coords['stimulus'].variable._data = pd.array(['a', 'bc', 'd'], dtype=STR)
        assert isinstance(assembly['stimulus'].dtype, pd.StringDtype)
    return assembly


@pytest.mark.parametrize('text', ['object', 'str'])
def test_text_coordinate_becomes_unicode(text):
    result = fix_xr_dtypes(_assembly(text))
    stimulus = result['stimulus']
    assert isinstance(stimulus.variable._data, np.ndarray) and stimulus.dtype == np.dtype('<U2')
    assert stimulus.values.tolist() == ['a', 'bc', 'd'] and stimulus.dims == ('presentation',)
    assert result['part_number'].dtype == np.int64
    np.testing.assert_array_equal(result.values, np.arange(6.).reshape(3, 2))


def test_attributes_do_not_depend_on_the_text_dtype():
    attributes = [fix_xr_dtypes(_assembly(text))['stimulus'].attrs for text in ('object', 'str')]
    assert attributes[0] == attributes[1]
