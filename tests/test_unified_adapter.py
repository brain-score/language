import pytest
import numpy as np
import pandas as pd
import xarray as xr
from unittest.mock import MagicMock, patch

from brainscore_core.compatibility import ExecutionNotFeasibleError
from brainscore_core.contract import TaskContext, Subject
from brainscore_core.streaming_helpers import neural_response
from brainscore_core.supported_data_standards.brainio.assemblies import NeuroidAssembly
from brainscore_core.supported_data_standards.brainio.stimuli import StimulusSet
from brainscore_language.compat.unified_adapter import LanguageModelAdapter


def _make_legacy_model(identifier='mock-gpt2', region_layer_mapping=None,
                       identifier_is_method=True):
    """Create a mock legacy ArtificialSubject."""
    legacy = MagicMock()

    if identifier_is_method:
        # Language's identifier() is a method
        legacy.identifier = MagicMock(return_value=identifier)
    else:
        # After load_model(), identifier may be overwritten to a string
        legacy.identifier = identifier

    legacy.digest_text.return_value = {'behavior': 'mock_behavior'}
    legacy.start_behavioral_task.return_value = None
    legacy.start_neural_recording.return_value = None

    if region_layer_mapping is not None:
        legacy.region_layer_mapping = region_layer_mapping
    else:
        del legacy.region_layer_mapping

    # Remove current_tokens by default
    del legacy.current_tokens

    return legacy


class _FakeStimulusSet:
    """Minimal StimulusSet stand-in with columns and indexing."""

    def __init__(self, data, column_name='sentence'):
        self._data = data
        self._column_name = column_name
        self.columns = [column_name, 'stimulus_id']

    def __getitem__(self, key):
        if key == self._column_name:
            return MagicMock(values=self._data)
        raise KeyError(key)


def _language_stimulus_set():
    stimuli = StimulusSet(pd.DataFrame({
        'stimulus_id': ['s0', 's1'],
        'sentence': ['the quick brown', 'fox jumps'],
        'object_name': ['sentence0', 'sentence1'],
        'context_id': ['passage', 'passage'],
    }))
    stimuli.identifier = 'synthetic-language'
    return stimuli


def _language_neural_assembly():
    return NeuroidAssembly(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        coords={
            'stimulus_id': ('presentation', ['s0', 's1']),
            'object_name': ('presentation', ['sentence0', 'sentence1']),
            'sentence': ('presentation', ['the quick brown', 'fox jumps']),
            'context_id': ('presentation', ['passage', 'passage']),
            'neuroid_id': ('neuroid', ['language.0', 'language.1']),
            'layer': ('neuroid', ['language', 'language']),
        },
        dims=['presentation', 'neuroid'],
    ).reset_index('presentation')


class TestLanguageAdapterIsASubject:

    def test_isinstance(self):
        # score() wraps a model that is not a Subject; the adapter must not be wrapped again.
        from brainscore_core.contract import Subject
        adapter = LanguageModelAdapter(_make_legacy_model())
        assert isinstance(adapter, Subject)
        assert type(adapter).__bases__ == (Subject,)    # no other base class


class TestLanguageAdapterIdentity:

    def test_identifier_from_method(self):
        """Language uses identifier() as a method, not a property."""
        legacy = _make_legacy_model(identifier='distilgpt2', identifier_is_method=True)
        adapter = LanguageModelAdapter(legacy)
        assert adapter.identifier == 'distilgpt2'

    def test_identifier_from_string_attribute(self):
        """After load_model(), identifier may be a string attribute."""
        legacy = _make_legacy_model(identifier='gpt2-xl', identifier_is_method=False)
        adapter = LanguageModelAdapter(legacy)
        assert adapter.identifier == 'gpt2-xl'

    def test_declares_text_channel_only(self):
        adapter = LanguageModelAdapter(_make_legacy_model())
        assert adapter.in_channels == {'text'}
        assert adapter.required_channels == {'text'}

    def test_region_layer_map_from_attribute(self):
        legacy = _make_legacy_model(
            region_layer_mapping={'language_system': 'transformer.h.11'}
        )
        adapter = LanguageModelAdapter(legacy)
        assert adapter.region_layer_map == {'language_system': 'transformer.h.11'}

    def test_region_layer_map_empty_when_no_mapping(self):
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)
        assert adapter.region_layer_map == {}

    @pytest.mark.parametrize('identifier', [
        'randomembedding-100', 'randomembedding-1600', 'glove-840b', 'oasm-sigma0', 'oasm-sigma1.0', 'oasm-sigma4.8',
    ])
    def test_embedding_declarations_without_a_layer_map(self, identifier):
        adapter = LanguageModelAdapter(_make_legacy_model(identifier=identifier))
        assert adapter.out_channels == {
            'neural:language_system',
            'neural:language_system_left_hemisphere',
            'neural:language_system_right_hemisphere',
        }
        assert adapter.region_layer_map == {}

    def test_every_registered_oasm_model_declares_its_neural_outputs(self):
        # The OASM control models record at every target and have no layer map; an old neural
        # benchmark must find its region among their declared outputs (production scores them).
        import brainscore_language.models.oasm  # noqa: F401  registers the OASM identifiers; needs numpy and scipy only
        from brainscore_language import model_registry
        from brainscore_language.compat.unified_adapter import _LEGACY_OUTPUT_CHANNELS
        registered = [identifier for identifier in model_registry if identifier.startswith('oasm-')]
        assert registered, 'no OASM model is registered'
        assert all('neural:language_system' in _LEGACY_OUTPUT_CHANNELS.get(identifier, ()) for identifier in registered)

    def test_a_model_that_records_one_target_declares_only_that_target(self):
        adapter = LanguageModelAdapter(_make_legacy_model(identifier='llada-8b-base'))
        assert adapter.out_channels == {'neural:language_system'}

    def test_explicit_output_declaration_is_copied(self):
        channels = {'neural:custom_region'}
        adapter = LanguageModelAdapter(_make_legacy_model(), out_channels=channels)
        channels.add('behavior')
        assert adapter.out_channels == {'neural:custom_region'}
        returned = adapter.out_channels
        returned.add('behavior')
        assert adapter.out_channels == {'neural:custom_region'}

    def test_empty_output_declaration_is_respected(self):
        adapter = LanguageModelAdapter(_make_legacy_model(), out_channels=set())
        assert adapter.out_channels == set()

    def test_unmapped_behavior_model_does_not_gain_neural_outputs(self):
        adapter = LanguageModelAdapter(_make_legacy_model(identifier='earley-parser'))
        assert adapter.out_channels == {'behavior'}


class TestEmbeddingSessions:

    @pytest.mark.parametrize('identifier', [
        'randomembedding-100', 'randomembedding-1600',
    ])
    @pytest.mark.parametrize('target', [
        'language_system',
        'language_system_left_hemisphere',
        'language_system_right_hemisphere',
    ])
    def test_loaded_embedding_facade_matches_legacy_exactly(
            self, identifier, target, monkeypatch):
        from brainscore_language import load_model
        from brainscore_core.legacy_facade import LegacyBenchmarkFacade

        monkeypatch.setenv('BS_INSTALL_DEPENDENCIES', 'no')
        adapter = load_model(identifier)
        legacy = load_model(identifier)._legacy
        text = ['the quick brown', 'fox jumps']
        legacy.start_neural_recording(target, 'fMRI')
        expected = legacy.digest_text(text)['neural']

        facade = LegacyBenchmarkFacade(adapter)
        facade.start_neural_recording(target, 'fMRI')
        for _ in range(2):
            actual = facade.digest_text(text)['neural']
            xr.testing.assert_identical(actual, expected)
        assert adapter._legacy.neural_recordings == [(target, 'fMRI')]

    def test_loaded_embedding_typed_session_matches_legacy(self, monkeypatch):
        from brainscore_language import load_model

        monkeypatch.setenv('BS_INSTALL_DEPENDENCIES', 'no')
        adapter = load_model('randomembedding-100')
        stimuli = _language_stimulus_set()
        legacy = load_model('randomembedding-100')._legacy
        legacy.start_neural_recording('language_system', 'fMRI')
        expected = legacy.digest_text(list(stimuli['sentence']))['neural']

        actual = neural_response(adapter, stimuli, ['neural:language_system'])
        np.testing.assert_array_equal(actual.values, expected.values)
        assert list(actual['stimulus_id'].values) == list(stimuli['stimulus_id'])
        assert list(actual['object_name'].values) == list(stimuli['object_name'])

    def test_embedding_rejects_behavior_before_compute(self):
        from brainscore_core.legacy_facade import LegacyBenchmarkFacade

        legacy = _make_legacy_model(identifier='randomembedding-100')
        facade = LegacyBenchmarkFacade(LanguageModelAdapter(legacy))
        from brainscore_core.compatibility import CompatibilityError
        with pytest.raises(CompatibilityError, match="no 'behavior' output"):   # before any input: N/A
            facade.start_behavioral_task('next_word')
        legacy.start_behavioral_task.assert_not_called()
        legacy.digest_text.assert_not_called()


class TestLanguageAdapterProcess:

    def test_process_extracts_sentence_column(self):
        legacy = _make_legacy_model()
        legacy.digest_text.return_value = {'behavior': 'behavioral_assembly'}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_task(TaskContext(task_type='next_word'))
        stimuli = _FakeStimulusSet(['the quick brown', 'fox jumps'])

        result = adapter.process(stimuli)

        legacy.digest_text.assert_called_once_with(['the quick brown', 'fox jumps'])
        assert result == 'behavioral_assembly'

    def test_process_extracts_text_column(self):
        legacy = _make_legacy_model()
        legacy.digest_text.return_value = {'behavior': 'behavioral_assembly'}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_task(TaskContext(task_type='next_word'))
        stimuli = _FakeStimulusSet(['hello world'], column_name='text')

        result = adapter.process(stimuli)

        legacy.digest_text.assert_called_once_with(['hello world'])

    def test_process_passes_raw_text_when_no_columns(self):
        legacy = _make_legacy_model()
        legacy.digest_text.return_value = {'behavior': 'behavioral_assembly'}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_task(TaskContext(task_type='next_word'))

        result = adapter.process(['the quick brown'])

        legacy.digest_text.assert_called_once_with(['the quick brown'])

    def test_process_returns_identical_output_to_digest_text_behavioral(self):
        """Core requirement: process() extracts the right assembly from digest_text dict."""
        legacy = _make_legacy_model()
        sentinel = object()
        legacy.digest_text.return_value = {'behavior': sentinel}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_task(TaskContext(task_type='next_word'))

        result = adapter.process(['text'])
        assert result is sentinel

    def test_process_returns_neural_when_recording(self):
        legacy = _make_legacy_model()
        neural_sentinel = object()
        legacy.digest_text.return_value = {'neural': neural_sentinel}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_recording('language_system')

        result = adapter.process(['text'])
        assert result is neural_sentinel

    def test_process_prefers_neural_when_both_active(self):
        """When both task and recording are active, neural takes precedence."""
        legacy = _make_legacy_model()
        neural = object()
        behavior = object()
        legacy.digest_text.return_value = {'neural': neural, 'behavior': behavior}
        adapter = LanguageModelAdapter(legacy)
        adapter.start_recording('language_system')
        adapter.start_task(TaskContext(task_type='next_word'))

        result = adapter.process(['text'])
        assert result is neural

    def test_process_single_key_fallback(self):
        """When only one key in dict and no mode set, return that value."""
        legacy = _make_legacy_model()
        sentinel = object()
        legacy.digest_text.return_value = {'behavior': sentinel}
        adapter = LanguageModelAdapter(legacy)

        result = adapter.process(['text'])
        assert result is sentinel

    def test_neural_response_participate_matches_legacy_process_exactly(self):
        stimuli = _language_stimulus_set()
        expected = _language_neural_assembly()

        legacy_expected = _make_legacy_model(
            region_layer_mapping={'language_system': 'language'}
        )
        legacy_expected.digest_text.return_value = {'neural': expected}
        expected_adapter = LanguageModelAdapter(legacy_expected)
        expected_adapter.start_recording('language_system')
        legacy_output = expected_adapter.process(stimuli)

        legacy_stream = _make_legacy_model(
            region_layer_mapping={'language_system': 'language'}
        )
        legacy_stream.digest_text.return_value = {'neural': expected}
        stream_adapter = LanguageModelAdapter(legacy_stream)
        scored = neural_response(
            stream_adapter, stimuli, ['neural:language_system']
        )

        xr.testing.assert_identical(scored, legacy_output)
        legacy_stream.start_neural_recording.assert_called_once_with(
            'language_system', 'fMRI'
        )

    @pytest.mark.parametrize('channel', ['behavior', 'neural:language_system'])
    def test_typed_session_refuses_variance_before_any_legacy_call(self, channel):
        from brainscore_core.streaming_helpers import stimulus_session
        legacy = _make_legacy_model(
            region_layer_mapping={'language_system': 'language'})
        session = stimulus_session(_language_stimulus_set(), (channel,), task=TaskContext(task_type='next_word'))
        session._settings = {'require_variance': True}
        with pytest.raises(ExecutionNotFeasibleError, match='trial-to-trial variance'):
            LanguageModelAdapter(legacy).participate(session)
        legacy.start_behavioral_task.assert_not_called()
        legacy.start_neural_recording.assert_not_called()
        legacy.digest_text.assert_not_called()
        assert session.emitted == []


class TestLanguageAdapterLegacyMethods:

    def test_digest_text_delegates(self):
        """Existing benchmarks call digest_text() directly on the adapter."""
        legacy = _make_legacy_model()
        result_dict = {'behavior': 'behavioral_assembly'}
        legacy.digest_text.return_value = result_dict
        adapter = LanguageModelAdapter(legacy)

        result = adapter.digest_text(['the quick brown'])

        assert result is result_dict
        legacy.digest_text.assert_called_once_with(['the quick brown'])

    def test_start_behavioral_task_delegates(self):
        """Existing benchmarks call start_behavioral_task() directly."""
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)

        adapter.start_behavioral_task('next_word')

        legacy.start_behavioral_task.assert_called_once_with('next_word')
        assert adapter._task_active is True

    def test_start_neural_recording_delegates(self):
        """Existing benchmarks call start_neural_recording() directly."""
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)

        adapter.start_neural_recording('language_system', 'fMRI')

        legacy.start_neural_recording.assert_called_once_with('language_system', 'fMRI')
        assert adapter._recording_active is True


class TestLanguageAdapterStartTask:

    def test_start_task_unwraps_to_single_arg(self):
        """New API: start_task(TaskContext(...))."""
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)
        ctx = TaskContext(task_type='next_word')

        adapter.start_task(ctx)

        legacy.start_behavioral_task.assert_called_once_with('next_word')


class TestLanguageAdapterStartRecording:

    def test_start_recording_with_explicit_type(self):
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)

        adapter.start_recording('language_system', recording_type='ECoG')

        legacy.start_neural_recording.assert_called_once_with('language_system', 'ECoG')

    def test_start_recording_default_fmri(self):
        """Default recording_type for language is 'fMRI'."""
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)

        adapter.start_recording('language_system')

        legacy.start_neural_recording.assert_called_once_with('language_system', 'fMRI')


class TestLanguageAdapterReset:

    def test_reset_clears_state(self):
        legacy = _make_legacy_model()
        adapter = LanguageModelAdapter(legacy)
        adapter.start_task(TaskContext(task_type='next_word'))
        adapter.start_recording('language_system')

        adapter.reset()

        assert adapter._recording_active is False
        assert adapter._task_active is False

    def test_reset_clears_current_tokens(self):
        legacy = _make_legacy_model()
        # Re-add current_tokens for this test
        legacy.current_tokens = ['some', 'tokens']
        adapter = LanguageModelAdapter(legacy)

        adapter.reset()

        assert legacy.current_tokens is None


@pytest.mark.parametrize('defect', ['short', 'duplicate_part_number', 'wrong_stimulus'])
def test_table_rejects_invalid_row_correspondence(defect):
    stimuli = _language_stimulus_set()
    output = _language_neural_assembly()
    if defect == 'short':
        output = output.isel(presentation=[0])
    elif defect == 'duplicate_part_number':
        output = output.assign_coords(part_number=('presentation', [0, 0]))
    else:
        output = output.assign_coords(stimulus=('presentation', ['wrong', 'text']))
    legacy = _make_legacy_model()
    legacy.digest_text.return_value = {'neural': output}
    adapter = LanguageModelAdapter(legacy)
    adapter.start_recording('language_system')
    with pytest.raises(ValueError, match='presentation|part_number|stimulus coordinates'):
        adapter.process(stimuli)


def test_table_reorders_by_legacy_part_number_before_attaching_ids():
    stimuli = _language_stimulus_set()
    expected = _language_neural_assembly()
    expected.attrs['provenance'] = 'legacy-extractor'
    output = expected.assign_coords(part_number=('presentation', [0, 1])).isel(presentation=[1, 0])
    legacy = _make_legacy_model()
    legacy.digest_text.return_value = {'neural': output}
    adapter = LanguageModelAdapter(legacy)
    adapter.start_recording('language_system')
    actual = adapter.process(stimuli)
    np.testing.assert_array_equal(actual.values, expected.values)
    assert list(actual.stimulus_id.values) == ['s0', 's1']
    assert actual.attrs == expected.attrs


class TestLanguageAutoWrapping:

    def test_load_model_wraps_legacy(self):
        """load_model() should wrap a legacy ArtificialSubject in LanguageModelAdapter."""
        import brainscore_language
        legacy = _make_legacy_model(identifier='test-gpt2', identifier_is_method=False)

        with patch.object(brainscore_language, 'model_registry',
                          {'test-gpt2': lambda: legacy}):
            with patch('brainscore_language.import_plugin'):
                model = brainscore_language.load_model('test-gpt2')

        assert isinstance(model, Subject)
        assert isinstance(model, LanguageModelAdapter)
        # After load_model, identifier was overwritten to string 'test-gpt2'
        assert model.identifier == 'test-gpt2'

    def test_load_model_wrapped_legacy_participate_scores(self):
        import brainscore_language
        expected = _language_neural_assembly()
        legacy = _make_legacy_model(
            identifier='test-gpt2',
            identifier_is_method=False,
            region_layer_mapping={'language_system': 'language'},
        )
        legacy.digest_text.return_value = {'neural': expected}

        with patch.object(brainscore_language, 'model_registry',
                          {'test-gpt2': lambda: legacy}):
            with patch('brainscore_language.import_plugin'):
                model = brainscore_language.load_model('test-gpt2')

        scored = neural_response(
            model, _language_stimulus_set(), ['neural:language_system']
        )

        assert isinstance(model, LanguageModelAdapter)
        xr.testing.assert_identical(scored, expected)

    def test_load_model_does_not_double_wrap_unified(self):
        """If the model is already a Subject, do not wrap it."""
        import brainscore_language

        class NativeSubject(Subject):
            identifier = 'native-subject'
            in_channels = set()
            out_channels = set()

            def participate(self, session):
                pass

            def reset(self):
                pass

        native = NativeSubject()

        with patch.object(brainscore_language, 'model_registry',
                          {'native-lang': lambda: native}):
            with patch('brainscore_language.import_plugin'):
                model = brainscore_language.load_model('native-lang')

        assert model is native
        assert not isinstance(model, LanguageModelAdapter)


# --- legacy benchmarks through the permanent facade -----------------------

@pytest.mark.parametrize('neural,behavior', [(True, False), (False, True), (True, True)])
def test_legacy_facade_preserves_language_outputs_in_one_call(neural, behavior):
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
    legacy = _make_legacy_model(region_layer_mapping={'language_system': 'language'})
    expected = {}
    if neural:
        expected['neural'] = _language_neural_assembly()
    if behavior:
        expected['behavior'] = BehavioralAssembly(np.array([1., 2.]), dims=['presentation'])
    legacy.digest_text.return_value = expected
    facade = LegacyBenchmarkFacade(LanguageModelAdapter(legacy))
    if neural:
        facade.start_neural_recording('language_system', recording_type='spikes')
    if behavior:
        facade.start_behavioral_task('reading_times')
    text = np.array(['the quick brown', 'fox jumps'])
    actual = facade.digest_text(text)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert actual[key] is expected[key]
    assert legacy.digest_text.call_count == 1
    assert legacy.digest_text.call_args.args[0] is text
    if neural:
        legacy.start_neural_recording.assert_called_once_with('language_system', 'spikes')
    if behavior:
        legacy.start_behavioral_task.assert_called_once_with('reading_times')


def test_scoring_wraps_the_adapter_for_a_legacy_language_benchmark(monkeypatch):
    import brainscore_language
    from brainscore_core.metrics import Score

    class LegacyBenchmark:
        identifier = 'legacy-language'

        def __call__(self, candidate):
            candidate.start_neural_recording('language_system', 'fMRI')
            output = candidate.digest_text(['one sentence', 'another'])
            score = Score([1.0], coords={'aggregation': ['center']}, dims=['aggregation'])
            score.attrs.update(candidate=type(candidate).__name__, output=output)
            return score

    legacy = _make_legacy_model(region_layer_mapping={'language_system': 'language'})
    legacy.digest_text.return_value = {'neural': _language_neural_assembly()}
    monkeypatch.setattr(brainscore_language, 'import_plugin', lambda *a, **k: None)
    monkeypatch.setitem(brainscore_language.benchmark_registry, 'legacy-language', LegacyBenchmark)
    monkeypatch.setattr(brainscore_language, 'load_model', lambda _: LanguageModelAdapter(legacy))
    score = brainscore_language._run_score('m', 'legacy-language', check_mem=False)
    assert score.attrs['candidate'] == 'LegacyBenchmarkFacade'
    assert score.attrs['output']['neural'] is legacy.digest_text.return_value['neural']
    assert legacy.digest_text.call_args.args[0] == ['one sentence', 'another']
    legacy.start_neural_recording.assert_called_once_with('language_system', 'fMRI')
    assert score.attrs['compatibility']['match'] == 'full'


def test_recording_registration_is_applied_once_per_configuration():
    """Legacy subjects append registrations; a benchmark registers once, so does the adapter."""
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    legacy = _make_legacy_model(region_layer_mapping={'language_system': 'language'})
    legacy.digest_text.return_value = {'neural': _language_neural_assembly()}
    adapter = LanguageModelAdapter(legacy)
    facade = LegacyBenchmarkFacade(adapter)
    facade.start_neural_recording('language_system', recording_type='fMRI')
    # two parts each, as the two rows of the stand-in answer (an answer claims one trial per stimulus it names)
    facade.digest_text(['the quick brown', 'fox jumps'])
    facade.digest_text(['the slow brown', 'fox sleeps'])
    legacy.start_neural_recording.assert_called_once_with('language_system', 'fMRI')
    assert legacy.digest_text.call_count == 2
    adapter.start_neural_recording('language_system', 'spikes')  # a new registration
    assert legacy.start_neural_recording.call_count == 2
    adapter.reset()
    adapter.start_neural_recording('language_system', 'fMRI')
    assert legacy.start_neural_recording.call_count == 3


def test_behavioral_task_is_applied_once_per_configuration():
    legacy = _make_legacy_model(region_layer_mapping={'language_system': 'language'})
    adapter = LanguageModelAdapter(legacy)
    adapter.start_behavioral_task('reading_times')
    adapter.start_behavioral_task('reading_times')
    legacy.start_behavioral_task.assert_called_once_with('reading_times')
    adapter.start_behavioral_task('next_word')
    assert legacy.start_behavioral_task.call_count == 2


# --- the session's requested channel selects the output ---------------------

class _AppendingSubject:
    """HuggingfaceSubject-like: registrations persist; digest_text returns every configured output."""

    def __init__(self):
        self.region_layer_mapping = {'language_system': 'transformer.h.5'}
        self.neural_recordings, self.behavioral_task = [], None
        self.digests = 0

    def identifier(self):
        return 'appending-lm'

    def start_neural_recording(self, target, recording_type):
        self.neural_recordings.append((target, recording_type))

    def start_behavioral_task(self, task):
        self.behavioral_task = task

    def digest_text(self, text):
        from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
        self.digests += 1
        text = [text] if isinstance(text, str) else list(text)
        coords = {'stimulus': ('presentation', text),
                  'part_number': ('presentation', list(range(len(text))))}
        out = {}
        if self.behavioral_task is not None:
            out['behavior'] = BehavioralAssembly(np.array(['w'] * len(text)), coords=coords,
                                                 dims=['presentation'])
        if self.neural_recordings:
            out['neural'] = NeuroidAssembly(np.zeros((len(text), 2)), dims=['presentation', 'neuroid'],
                                            coords={**coords, 'neuroid_id': ('neuroid', ['a', 'b'])})
        return out

    def reset(self):
        self.neural_recordings, self.behavioral_task = [], None


def _next_word_task():
    from brainscore_core.legacy_facade import text_stimulus_set
    stimuli = text_stimulus_set(['the cat', 'sat on'])
    return stimuli, TaskContext(task_type='next_word')


def test_neural_then_behavior_session_returns_behavior():
    from brainscore_core.streaming_helpers import behavioral_response
    from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
    stimuli, task = _next_word_task()
    adapter = LanguageModelAdapter(_AppendingSubject())
    neural = neural_response(adapter, stimuli, ['neural:language_system'])
    assert isinstance(neural, NeuroidAssembly) and neural.shape == (2, 2)
    behavior = behavioral_response(adapter, stimuli, task)
    assert isinstance(behavior, BehavioralAssembly)
    assert list(behavior.values) == ['w', 'w']           # the legacy behavioral output


def test_behavior_then_neural_session_returns_neural():
    from brainscore_core.streaming_helpers import behavioral_response
    from brainscore_core.supported_data_standards.brainio.assemblies import BehavioralAssembly
    stimuli, task = _next_word_task()
    adapter = LanguageModelAdapter(_AppendingSubject())
    behavior = behavioral_response(adapter, stimuli, task)
    assert isinstance(behavior, BehavioralAssembly) and list(behavior.values) == ['w', 'w']
    neural = neural_response(adapter, stimuli, ['neural:language_system'])
    assert isinstance(neural, NeuroidAssembly)
    assert neural.shape == (2, 2) and not neural.values.any()   # the legacy zeros


def test_direct_process_still_prefers_the_configured_recording():
    stimuli, _ = _next_word_task()
    legacy = _AppendingSubject()
    adapter = LanguageModelAdapter(legacy)
    adapter.start_behavioral_task('next_word')
    adapter.start_neural_recording('language_system', 'fMRI')
    activity = adapter.process(stimuli)
    assert isinstance(activity, NeuroidAssembly)
    assert activity.shape == (2, 2) and not activity.values.any()   # the legacy zeros


def test_typed_joint_neural_and_behavior_request_is_unchanged():
    from brainscore_core.streaming_helpers import stimulus_session
    stimuli, task = _next_word_task()
    legacy = _AppendingSubject()
    session = stimulus_session(stimuli, ['behavior', 'neural:language_system'], task=task)
    from brainscore_core.compatibility import ExecutionNotFeasibleError
    with pytest.raises(ExecutionNotFeasibleError):
        LanguageModelAdapter(legacy).participate(session)
    assert legacy.digests == 0


@pytest.mark.parametrize('neural,behavior', [(True, False), (False, True), (True, True)])
def test_facade_after_typed_sessions_returns_one_legacy_call(neural, behavior):
    from brainscore_core.legacy_facade import LegacyBenchmarkFacade
    from brainscore_core.streaming_helpers import behavioral_response
    stimuli, task = _next_word_task()
    legacy = _AppendingSubject()
    adapter = LanguageModelAdapter(legacy)
    neural_response(adapter, stimuli, ['neural:language_system'])
    behavioral_response(adapter, stimuli, task)
    facade = LegacyBenchmarkFacade(adapter)
    facade.reset()
    if neural:
        facade.start_neural_recording('language_system', recording_type='fMRI')
    if behavior:
        facade.start_behavioral_task('next_word')
    before = legacy.digests
    actual = facade.digest_text(['the cat', 'sat on'])
    assert legacy.digests == before + 1
    assert set(actual) == {k for k, on in (('neural', neural), ('behavior', behavior)) if on}


class _RealInterfaceLegacySubject:
    """An old language subject with the real behavioral tasks: next_word and reading_times."""

    def __init__(self):
        self.calls = []

    def identifier(self):
        return 'legacy-real-interface'

    def start_behavioral_task(self, task):
        self.calls.append(task)
        if task not in ('next_word', 'reading_times'):
            raise NotImplementedError(f'task {task!r} is not supported')

    def digest_text(self, text):
        self.calls.append('digest_text')
        raise AssertionError('never called')


class TestLanguageAdapterHasNoChoice:
    """An old language model has no forced-choice task, so the adapter declares no choice
    and a benchmark that requests behavior:choice is N/A before any call."""

    def test_a_choice_benchmark_is_not_applicable_before_any_call(self):
        from types import SimpleNamespace
        from brainscore_core.compatibility import CompatibilityError, check_channel_compatibility
        legacy = _RealInterfaceLegacySubject()
        adapter = LanguageModelAdapter(legacy)
        assert 'behavior:choice' not in adapter.out_channels and 'behavior' in adapter.out_channels
        roar_text = SimpleNamespace(identifier='Yeatman2021-lexical_decision-text', trial_memory='none',
                                    required_input_channels={'text', 'instruction'},
                                    requested_output_channels={'behavior:choice'})
        with pytest.raises(CompatibilityError, match='behavior:choice'):
            check_channel_compatibility(adapter, roar_text)
        assert legacy.calls == []


class TestOneSessionAtATime:
    """One adapter holds the task and recording state of one session (unified issue 81)."""

    @staticmethod
    def _run(subject):
        stimuli, _ = _next_word_task()
        return neural_response(subject, stimuli, ['neural:language_system'])

    @staticmethod
    def _adapter(during_digest=None):
        class Legacy(_AppendingSubject):
            def digest_text(self, text):
                if during_digest is not None:
                    during_digest()
                return super().digest_text(text)
        legacy = Legacy()
        return LanguageModelAdapter(legacy), legacy

    def test_a_second_session_during_the_first_is_refused(self):
        refusals = []

        def nested():
            if not refusals:
                with pytest.raises(RuntimeError, match='one session at a time') as refusal:
                    self._run(adapter)
                refusals.append(str(refusal.value))
        adapter, _ = self._adapter(nested)
        assert isinstance(self._run(adapter), NeuroidAssembly)   # the refused call did not end it
        assert 'appending-lm' in refusals[0]

    def test_a_session_from_another_thread_is_refused(self):
        import threading
        started, release, outcome, errors = threading.Event(), threading.Event(), {}, []

        def slow():
            if threading.current_thread().name == 'first-session':
                started.set()
                assert release.wait(5)
        adapter, _ = self._adapter(slow)

        def run_first():
            outcome['first'] = self._run(adapter)
        first = threading.Thread(target=run_first, name='first-session')
        first.start()
        assert started.wait(5)
        try:
            self._run(adapter)
        except RuntimeError as error:
            errors.append(error)
        finally:
            release.set()
            first.join(5)
        assert errors and 'one session at a time' in str(errors[0])
        assert not first.is_alive()
        assert isinstance(outcome.get('first'), NeuroidAssembly)   # the first finished successfully

    def test_a_new_session_runs_after_a_session_that_failed(self):
        controls = {'fail': True}

        def failing():
            if controls['fail']:
                raise ValueError('legacy failure')
        adapter, _ = self._adapter(failing)
        with pytest.raises(ValueError, match='legacy failure'):
            self._run(adapter)
        controls['fail'] = False
        assert isinstance(self._run(adapter), NeuroidAssembly)

    def test_two_sessions_in_sequence_run_as_before(self):
        adapter, legacy = self._adapter()
        for _ in range(2):
            assert isinstance(self._run(adapter), NeuroidAssembly)
        assert legacy.digests == 2
        assert len(legacy.neural_recordings) == 1          # the same setup is not sent again
        region, recording_type = legacy.neural_recordings[0]
        assert region == 'language_system'
        assert recording_type == 'fMRI'


def test_a_session_with_no_requested_output_is_told_to_request_one():
    from brainscore_core.streaming import Session
    with pytest.raises(ValueError, match='at least one'):
        LanguageModelAdapter(_AppendingSubject()).participate(Session([], []))


def test_a_legacy_text_session_gives_each_region_only_its_neuroids():
    """One digest_text for two regions: each channel gets its region's part, as the core driver."""
    from brainscore_core.streaming import Session

    class TwoRegions(_AppendingSubject):
        def __init__(self):
            super().__init__()
            self.region_layer_mapping = {'early': 'transformer.h.1', 'late': 'transformer.h.5'}

        def digest_text(self, text):
            regions = [target for target, _ in self.neural_recordings]
            return {'neural': NeuroidAssembly(
                np.zeros((len(text), len(regions))), dims=['presentation', 'neuroid'],
                coords={'stimulus': ('presentation', list(text)),
                        'neuroid_id': ('neuroid', regions), 'region': ('neuroid', regions),
                        'layer': ('neuroid', [self.region_layer_mapping[r] for r in regions])})}

    session = Session([], ['neural:early', 'neural:late'])
    session._settings = {'legacy_text': ['a', 'b']}         # as the legacy facade sets it
    LanguageModelAdapter(TwoRegions()).participate(session)
    assert sorted(event.channel for event in session.emitted) == ['neural:early', 'neural:late']
    for event in session.emitted:
        assert event.payload['region'].values.tolist() == [event.channel.split(':')[1]]


class _PluginLegacySubject:
    """A legacy subject with plugin-specific names, like the Earley parser's grammar methods."""

    def __init__(self):
        self.grammar = None
        self.out_channels = {'neural:not-the-adapter'}
        self.in_channels = {'image'}

    def identifier(self):
        return 'plugin-legacy'

    def set_grammar(self, grammar):
        self.grammar = grammar

    def digest_text(self, text):
        return {'behavior': list(text)}


class TestLanguageAdapterPassesUnknownReads:
    """A read of a name the adapter lacks reaches the legacy model, as on Brain-Score 2.0."""

    def test_plugin_method_and_attribute_are_reachable(self):
        legacy = _PluginLegacySubject()
        adapter = LanguageModelAdapter(legacy)
        adapter.set_grammar('S -> NP VP')
        assert legacy.grammar == 'S -> NP VP'
        assert adapter.grammar == 'S -> NP VP'

    def test_adapter_names_win(self):
        adapter = LanguageModelAdapter(_PluginLegacySubject())
        assert adapter.out_channels == {'behavior'}     # the adapter's declaration, not the legacy attribute
        assert adapter.in_channels == {'text'}
        assert adapter.identifier == 'plugin-legacy'

    def test_an_adapter_property_that_raises_is_not_passed_on(self):
        class Raising(LanguageModelAdapter):
            @property
            def region_layer_map(self):
                raise AttributeError('inner failure')

        legacy = _PluginLegacySubject()
        legacy.region_layer_map = {'language_system': 'layer'}
        with pytest.raises(AttributeError, match='region_layer_map'):
            Raising(legacy).region_layer_map

    def test_a_name_absent_on_both_raises(self):
        adapter = LanguageModelAdapter(_PluginLegacySubject())
        with pytest.raises(AttributeError, match=r"LanguageModelAdapter.*_PluginLegacySubject.*'no_such_name'"):
            adapter.no_such_name
        assert not hasattr(adapter, 'no_such_name')

    def test_writes_stay_on_the_adapter(self):
        legacy = _PluginLegacySubject()
        adapter = LanguageModelAdapter(legacy)
        adapter.grammar = 'adapter value'
        assert legacy.grammar is None

    def test_special_and_unset_legacy_names_do_not_recurse(self):
        bare = LanguageModelAdapter.__new__(LanguageModelAdapter)   # __init__ has not set _legacy
        with pytest.raises(AttributeError, match='_legacy'):
            bare._legacy
        with pytest.raises(AttributeError, match='_legacy'):
            bare.set_grammar
        assert not hasattr(LanguageModelAdapter(_PluginLegacySubject()), '__no_such_special__')

    def test_copy_and_pickle_do_not_recurse(self):
        import copy
        import pickle
        adapter = LanguageModelAdapter(_PluginLegacySubject())
        for duplicate in (copy.copy(adapter), copy.deepcopy(adapter), pickle.loads(pickle.dumps(adapter))):
            assert duplicate.identifier == 'plugin-legacy'
            duplicate.set_grammar('S -> NP VP')
            assert duplicate.grammar == 'S -> NP VP'
