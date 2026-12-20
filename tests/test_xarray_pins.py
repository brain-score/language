"""Pin tests: the results of the language code that depends on the form of xarray, frozen on xarray 2022.3.0.

The expected values are in ``xarray_pins.json`` beside this file. They were made on xarray 2022.3.0 (numpy 1.26,
pandas 2.3) with ``python tests/test_xarray_pins.py --write``, before any repair. On a later xarray these tests show
each place where a result differs from the frozen one.

Each case is described in one form for each xarray: the class, the dimensions, the index names of each dimension,
the coordinates and levels as ``walk_coords`` gives them (name, dtype, values, attributes) grouped by their
dimensions, the data with its dtype, and the attributes, an assembly in an attribute described in the same form.
Floats are stored as hex text, so that a comparison is bit for bit. Text values are compared, not their dtype (object
on 2022.3.0, unicode later). The models, data and regressions are small stand-ins with exact arithmetic: the cases pin
the xarray steps of our code, not a model or a fit.
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from brainscore_core.metrics import Score
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly, walk_coords

PINS_PATH = Path(__file__).parent / 'xarray_pins.json'
# from xarray 2022.06 on, each MultiIndex level is a coordinate of its own
LEVELS_ARE_COORDINATES = 'create_index' in inspect.signature(xr.DataArray.stack).parameters

# A plain `sel` of one value of a level keeps the level as a scalar coordinate on later xarray; xarray 2022.3.0
# removed it. No caller of these sites reads the absence. The values of the scalar coordinates that stay are checked.
LATER_SCALAR_COORDINATES = {
    'sel_layer': {'layer': 'l1'},
    'pereira_load_data': {'experiment': '384sentences'},
}


# ---------------------------------------------------------------- description, the same form on each xarray

def _plain(value):
    """A value as JSON text: floats as hex text (bit for bit), text without its dtype."""
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()] if value.ndim else _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def _dtype(dtype):
    return 'text or object' if np.dtype(dtype).kind in 'OUS' else str(dtype)


def describe(value, depth=3):
    """An assembly, a dict or a plain value in a form that is the same on each xarray."""
    if isinstance(value, dict):
        return {str(key): describe(item, depth) for key, item in value.items()}
    if not isinstance(value, xr.DataArray):
        return _plain(value)
    coords = {}
    for name, dims, values in walk_coords(value):
        coords.setdefault(','.join(dims), []).append(
            [name, _dtype(np.asarray(values).dtype), _plain(np.asarray(values)),
             describe(dict(value.coords[name].attrs), depth=0)])
    return {
        'class': type(value).__name__,
        'dims': list(value.dims),
        'index_names': {dim: (list(value.indexes[dim].names) if dim in value.indexes else None)
                        for dim in value.dims},
        'coords': coords,
        'data': _plain(np.asarray(value.values)),
        'data_dtype': _dtype(value.dtype),
        'attrs': {str(key): (describe(item, depth - 1) if depth > 0 else type(item).__name__)
                  if isinstance(item, (xr.DataArray, dict)) else _plain(item)
                  for key, item in value.attrs.items()},
    }


# ---------------------------------------------------------------- inputs: small stand-ins with exact values

STIMULI = ['a b', 'c', 'd e f', 'g h', 'i', 'j k l m', 'n o', 'p', 'q r', 's t u']


def neural_data():
    """A recording of 10 sentences in 2 stories and 6 neuroids of 3 subjects, as the language data sets are."""
    return NeuroidAssembly(((np.arange(60) * 7) % 13).reshape(10, 6) / 4, coords={
        'stimulus_id': ('presentation', [f's{i}' for i in range(10)]),
        'stimulus': ('presentation', STIMULI),
        'story': ('presentation', ['A'] * 5 + ['B'] * 5),
        'passage_label': ('presentation', ['A'] * 5 + ['B'] * 5),
        'passage_index': ('presentation', [0, 1, 2, 3, 4] * 2),
        'sentence_id': ('presentation', [0, 0, 1, 1, 1, 2, 2, 3, 3, 3]),
        'neuroid_id': ('neuroid', [f'n{i}' for i in range(6)]),
        'subject_id': ('neuroid', ['x', 'x', 'y', 'y', 'z', 'z']),
    }, dims=['presentation', 'neuroid'])


def model_output(texts, layers=('l1', 'l2'), units=2):
    """The neural output of a language model for the text parts, with the coordinates of `HuggingfaceSubject`."""
    values = [[(len(text) * (layer + 1) + 3 * unit + part) / 4 for layer in range(len(layers)) for unit in range(units)]
              for part, text in enumerate(texts)]
    layer_names = [layer for layer in layers for _ in range(units)]
    return NeuroidAssembly(values, coords={
        'stimulus': ('presentation', list(texts)),
        'context': ('presentation', [' '.join(texts[:part + 1]) for part in range(len(texts))]),
        'part_number': ('presentation', list(range(len(texts)))),
        'layer': ('neuroid', layer_names),
        'region': ('neuroid', ['language_system'] * len(layer_names)),
        'recording_type': ('neuroid', ['fMRI'] * len(layer_names)),
        'neuron_number_in_layer': ('neuroid', list(range(units)) * len(layers)),
        'neuroid_id': ('neuroid', [f'{layer}--{unit}' for layer in layers for unit in range(units)]),
    }, dims=['presentation', 'neuroid'])


class Candidate:
    """A legacy language model that answers each text part from `model_output`."""

    def __init__(self, shuffle=False):
        self.shuffle = shuffle
        self.recordings = []

    def identifier(self):
        return 'stand-in'

    def start_neural_recording(self, recording_target, recording_type):
        self.recordings.append((recording_target, recording_type))

    def digest_text(self, text):
        output = model_output(list(text))
        if self.shuffle:  # the parts in another order; `part_number` gives the order
            output = output.isel(presentation=np.arange(len(text))[::-1])
        return {'neural': output}


class Regression:
    """A regression with exact arithmetic: the mean target plus half of the first source unit."""

    def fit(self, source, target):
        source, target = np.asarray(source), np.asarray(target)
        self.intercept_ = target.mean(axis=0)
        self.coef_ = np.arange(source.shape[1] * target.shape[1], dtype=float).reshape(source.shape[1], -1) / 8

    def predict(self, source):
        return np.asarray(source)[:, :1] / 2 + self.intercept_


def regression_metric(**kwargs):
    from brainscore_language.metrics.linear_predictivity.metric import (
        CrossRegressedCorrelation, XarrayRegression, pearsonr_correlation)
    # 4 test stimuli in each split: with the default of 1, each correlation is 0
    return CrossRegressedCorrelation(regression=XarrayRegression(Regression()), correlation=pearsonr_correlation(),
                                     crossvalidation_kwargs=dict(train_size=.6, test_size=.4, splits=3), **kwargs)


def presentation_neuroid():
    data = neural_data()
    return data.isel(neuroid=[0, 2, 3, 5])


# ---------------------------------------------------------------- cases

def case_rdm():
    from brainscore_language.metrics.rdm.metric import RDM
    return RDM()(presentation_neuroid())


def case_rdm_neuroid_first():
    from brainscore_language.metrics.rdm.metric import RDM
    return RDM()(presentation_neuroid().transpose('neuroid', 'presentation'))


def case_rdm_similarity():
    from brainscore_language.metrics.rdm.metric import RDM, RDMSimilarity
    assembly = presentation_neuroid()
    other = assembly.isel(presentation=[3, 1, 4, 0, 5, 9, 2, 6, 8, 7]) * 2 + np.arange(40).reshape(10, 4) % 3
    return RDMSimilarity()(RDM()(assembly), RDM()(other))


def case_rdm_metric():
    from brainscore_language.metrics.rdm.metric import RDMMetric
    assembly = presentation_neuroid()
    return RDMMetric()(assembly, assembly.isel(presentation=list(range(10))[::-1]) + assembly.values[::-1] % 2)


def case_rdm_crossvalidated():
    from brainscore_language import load_metric
    assembly = presentation_neuroid()
    return load_metric('rdm', crossvalidation_kwargs=dict(test_size=.5, splits=3))(
        assembly, assembly + assembly.values % 3)


def case_extract_coord():
    from brainscore_language.utils.transformations import extract_coord
    values, indices = extract_coord(neural_data(), 'story')
    return {'values': values, 'indices': indices}


def case_extract_coord_unique():
    from brainscore_language.utils.transformations import extract_coord
    values, indices = extract_coord(neural_data(), 'story', unique=True)
    return {'values': values, 'indices': indices}


def case_regression_one_neuroid_coordinate():
    from brainscore_language.metrics.linear_predictivity.metric import XarrayRegression
    source = model_output(STIMULI).reset_index('presentation')
    source['stimulus_id'] = 'presentation', [f's{i}' for i in range(10)]
    source = NeuroidAssembly(source)
    # a plain DataArray: in an assembly, one coordinate on a dimension becomes its index under the dimension name
    target = xr.DataArray(neural_data().values, coords={
        'stimulus_id': ('presentation', [f's{i}' for i in range(10)]),
        'story': ('presentation', ['A'] * 5 + ['B'] * 5),
        'neuroid_id': ('neuroid', [f'n{i}' for i in range(6)])}, dims=['presentation', 'neuroid'])
    regression = XarrayRegression(Regression())
    regression.fit(source, target)
    return regression.predict(source)


def case_regression_two_neuroid_coordinates():
    from brainscore_language.metrics.linear_predictivity.metric import XarrayRegression
    source = model_output(STIMULI).reset_index('presentation')
    source['stimulus_id'] = 'presentation', [f's{i}' for i in range(10)]
    source = NeuroidAssembly(source)
    regression = XarrayRegression(Regression())
    regression.fit(source, neural_data())
    return regression.predict(source)


def case_linear_metric_with_weights():
    data = neural_data()
    source = NeuroidAssembly(data.values[:, ::-1] * 3 % 5, coords={
        name: (dims, values) for name, dims, values in walk_coords(data)}, dims=data.dims)
    return regression_metric(store_regression_weights=True)(source, data)


def case_adapter_table():
    from brainscore_language.compat.unified_adapter import LanguageModelAdapter
    adapter = LanguageModelAdapter(Candidate(shuffle=True))
    stimuli = pd.DataFrame({'stimulus_id': [f's{i}' for i in range(5)], 'sentence': STIMULI[:5],
                            'context_id': ['A', 'B', 'A', 'B', 'A']})
    return adapter.process(stimuli)


def case_adapter_table_ungrouped():
    from brainscore_language.compat.unified_adapter import LanguageModelAdapter
    adapter = LanguageModelAdapter(Candidate())
    stimuli = pd.DataFrame({'stimulus_id': ['s0', 's1', 's2'], 'sentence': STIMULI[:3]})
    return adapter.process(stimuli)


def case_sel_layer():
    return model_output(STIMULI).sel(layer='l1')


def _benchmark(cls, ceiling=True):
    benchmark = object.__new__(cls)
    benchmark.data = neural_data()
    benchmark.metric = regression_metric()
    benchmark._ceiling = Score(.75) if ceiling else None
    return benchmark


def case_benchmark_pereira2018():
    from brainscore_language.benchmarks.pereira2018.benchmark import _Pereira2018Experiment
    return _benchmark(_Pereira2018Experiment)(Candidate())


def case_benchmark_blank2014():
    from brainscore_language.benchmarks.blank2014.benchmark import Blank2014
    return _benchmark(Blank2014)(Candidate())


def case_benchmark_fedorenko2016():
    from brainscore_language.benchmarks.fedorenko2016.benchmark import Fedorenko2016
    return _benchmark(Fedorenko2016)(Candidate())


def case_benchmark_tuckute2024():
    from brainscore_language.benchmarks.tuckute2024.benchmark import _Tuckute2024
    return _benchmark(_Tuckute2024, ceiling=False)(Candidate())


def case_pereira_load_data(monkeypatch):
    from brainscore_language.benchmarks.pereira2018 import benchmark as module
    data = neural_data()
    stored = NeuroidAssembly(np.concatenate([data.values, data.values[:4] + 1]), coords={
        **{name: ('presentation', np.concatenate([values, values[:4]]))
           for name, dims, values in walk_coords(data) if dims == ('presentation',)},
        'experiment': ('presentation', ['384sentences'] * 10 + ['243sentences'] * 4),
        **{name: ('neuroid', values) for name, dims, values in walk_coords(data) if dims == ('neuroid',)},
    }, dims=['presentation', 'neuroid'])
    stored.values[3, 5] = np.nan  # a subject without a value in this experiment
    stored.attrs['identifier'] = 'Pereira2018.language'
    monkeypatch.setattr(module, 'load_dataset', lambda identifier: stored.copy())
    return module._Pereira2018Experiment._load_data(None, '384sentences', atlas='language')


def case_extrapolation_ceiling():
    from brainscore_language.benchmarks.blank2014.ceiling import ExtrapolationCeiling

    class Ceiling(ExtrapolationCeiling):
        def fit(self, subject_subsamples, bootstrapped_scores):
            # exact arithmetic: a zero asymptote gives an end point that does not depend on the bits of `exp`
            return [0., 1 + abs(float(np.mean(bootstrapped_scores)))]

    return Ceiling(num_bootstraps=3)(assembly=neural_data(), metric=regression_metric())


def case_embedding_digest():
    from brainscore_language.model_helpers.embedding import EmbeddingSubject
    lookup = {word: np.array([len(word), ord(word[0]) % 7, ord(word[0]) % 5]) / 2 for word in 'abcdefg'}
    subject = EmbeddingSubject(identifier='stand-in', lookup=lookup, layer_name='projection')
    subject.start_neural_recording('language_system', 'fMRI')
    subject.start_neural_recording('language_system_left_hemisphere', 'fMRI')
    return subject.digest_text(['a b', 'c d e', 'f g'])['neural']


def case_fix_xr_dtypes_plain():
    from brainscore_language.utils.xarray import fix_xr_dtypes
    assembly = xr.DataArray(np.arange(6.).reshape(3, 2), dims=['presentation', 'neuroid'], coords={
        'stimulus': ('presentation', np.array(['a', 'b', 'c'], dtype=object)),
        'part_number': ('presentation', [0, 1, 2]),
        'neuroid_id': ('neuroid', np.array(['n1', 'n2'], dtype=object))})
    result = fix_xr_dtypes(assembly)
    return {'result': result, 'unicode': [str(result[name].dtype) for name in ('stimulus', 'neuroid_id')],
            'same_object': result is assembly}


CASES = {name[len('case_'):]: function for name, function in sorted(globals().items()) if name.startswith('case_')}


def run_case(name, monkeypatch=None):
    function = CASES[name]
    return function(monkeypatch) if 'monkeypatch' in inspect.signature(function).parameters else function()


# ---------------------------------------------------------------- tests

def _without_later_scalars(name, description):
    """On later xarray, check the scalar coordinates that a plain `sel` keeps, with their values, and remove them."""
    expected = LATER_SCALAR_COORDINATES.get(name)
    if not LEVELS_ARE_COORDINATES or not expected:
        return description
    scalars = {entry[0]: entry[2] for entry in description['coords'].get('', [])}
    assert {key: scalars.get(key) for key in expected} == expected
    kept = [entry for entry in description['coords'].get('', []) if entry[0] not in expected]
    coords = {key: value for key, value in description['coords'].items() if key != ''}
    if kept:
        coords[''] = kept
    return {**description, 'coords': coords}


@pytest.fixture(scope='module')
def pins():
    with open(PINS_PATH) as file:
        return json.load(file)


@pytest.mark.parametrize('name', sorted(CASES))
def test_pin(name, pins, monkeypatch):
    actual = _without_later_scalars(name, describe(run_case(name, monkeypatch)))
    assert actual == pins[name]


def test_all_cases_are_pinned(pins):
    assert sorted(pins) == sorted(CASES)


@pytest.mark.parametrize('name', ['rdm', 'rdm_neuroid_first', 'rdm_similarity', 'rdm_metric', 'rdm_crossvalidated'])
def test_later_form_gives_the_pins(name, pins, monkeypatch):
    """The branch of later xarray, forced on this xarray, gives the frozen results."""
    from brainscore_language.metrics.rdm import metric
    monkeypatch.setattr(metric, '_levels_are_coordinates', lambda assembly: True)
    assert describe(run_case(name, monkeypatch)) == pins[name]


def test_form_probe_follows_the_xarray():
    from brainscore_language.metrics.rdm.metric import _levels_are_coordinates
    assert _levels_are_coordinates(presentation_neuroid()) == LEVELS_ARE_COORDINATES
    assert not _levels_are_coordinates(xr.DataArray([1., 2.], dims='x', coords={'y': ('x', ['a', 'b'])}))


def test_rdm_similarity_calls_the_sort_of_a_subclass():
    """On xarray 2022.3.0 both RDMs go through `multishape_preserved_sort`, as before: a subclass can change it."""
    if LEVELS_ARE_COORDINATES:
        pytest.skip('later xarray sorts plain values')
    from brainscore_language.metrics.rdm.metric import RDM, RDMSimilarity
    calls = []

    class Reversed(RDMSimilarity):
        def multishape_preserved_sort(self, assembly):
            calls.append(type(assembly).__name__)
            sorted_assembly = super().multishape_preserved_sort(assembly)
            if len(calls) == 2:
                sorted_assembly = type(sorted_assembly)(sorted_assembly.values[::-1, ::-1], coords={
                    name: (dims, values) for name, dims, values in walk_coords(sorted_assembly)},
                    dims=sorted_assembly.dims)
            return sorted_assembly

    rdm = RDM()(presentation_neuroid())
    assert RDMSimilarity()(rdm, rdm) == 1
    assert Reversed()(rdm, rdm) < 1  # the reversed values of the subclass are compared
    assert calls == ['DataAssembly', 'DataAssembly']


def test_fix_xr_dtypes_refuses_a_multi_index():
    # on xarray 2022.3.0 the text cast of a MultiIndex coordinate raises; the function has no caller
    from brainscore_language.utils.xarray import fix_xr_dtypes
    with pytest.raises(ValueError):
        fix_xr_dtypes(model_output(STIMULI[:2]))


def test_concat_arguments_are_the_defaults_of_xarray_2022_3_0():
    """The concat calls of the language sites state these arguments; on xarray 2022.3.0 they are the defaults."""
    if LEVELS_ARE_COORDINATES:
        pytest.skip('the defaults of xarray 2022.3.0 are checked on xarray 2022.3.0')
    parameters = inspect.signature(xr.concat).parameters
    assert {name: parameters[name].default for name in ('coords', 'compat', 'join')} == \
           {'coords': 'different', 'compat': 'equals', 'join': 'outer'}


# ---------------------------------------------------------------- freeze

def write_pins():
    monkeypatch = pytest.MonkeyPatch()
    try:
        pins = {name: describe(run_case(name, monkeypatch)) for name in sorted(CASES)}
    finally:
        monkeypatch.undo()
    with open(PINS_PATH, 'w') as file:
        json.dump(pins, file, indent=1, sort_keys=True)
        file.write('\n')
    print(f'{len(pins)} cases written to {PINS_PATH}')


if __name__ == '__main__':
    if sys.argv[1:] != ['--write']:
        sys.exit('usage: python tests/test_xarray_pins.py --write')
    if LEVELS_ARE_COORDINATES:
        sys.exit('the pins are made on xarray 2022.3.0')
    write_pins()
