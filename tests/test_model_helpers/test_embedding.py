import importlib
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from brainscore_core.plugin_management.import_plugin import import_plugin
from brainscore_language import model_registry
from brainscore_language.artificial_subject import ArtificialSubject
from brainscore_language.model_helpers import embedding
from brainscore_language.model_helpers.embedding import GensimKeyedVectorsSubject, remove_punctuation

logging.basicConfig(level=logging.INFO)


class TestGensimNeural:
    @pytest.fixture(autouse=True)
    def _gensim(self):
        pytest.importorskip('gensim', reason='needs the extra `embedding`')

    @pytest.mark.parametrize('word, expected_vector', [
        ('the', [-0.082752, 0.67204, -0.149879]),
        ('quick', [1, 2, 3]),
        ('brown', [3, 2, 1]),
        ('fox', [8, 6, 1]),
        ('jumped', [0, 2, 3]),
        ('over', [0, 0, 0]),
    ])
    def test_by_word(self, word, expected_vector):
        model = GensimKeyedVectorsSubject(
            identifier='dummy', weights_file=Path(__file__).parent / 'mini_embeddings.word2vec', vector_size=3)
        model.start_neural_recording(recording_target=ArtificialSubject.RecordingTarget.language_system,
                                     recording_type=ArtificialSubject.RecordingType.fMRI)
        representations = model.digest_text(word)['neural']
        assert len(representations['presentation']) == 1
        assert representations['stimulus'].squeeze() == word
        assert len(representations['neuroid']) == 3

    def test_multi_word(self):
        model = GensimKeyedVectorsSubject(
            identifier='dummy', weights_file=Path(__file__).parent / 'mini_embeddings.word2vec', vector_size=3)
        text = 'the quick brown fox'
        model.start_neural_recording(recording_target=ArtificialSubject.RecordingTarget.language_system,
                                     recording_type=ArtificialSubject.RecordingType.fMRI)
        representations = model.digest_text(text)['neural']
        assert len(representations['presentation']) == 1
        assert representations['stimulus'].squeeze() == text
        assert len(representations['neuroid']) == 3

    def test_list_input(self):
        model = GensimKeyedVectorsSubject(
            identifier='dummy', weights_file=Path(__file__).parent / 'mini_embeddings.word2vec', vector_size=3)
        text = ['the quick', 'brown fox', 'jumps over', 'the lazy dog']
        model.start_neural_recording(recording_target=ArtificialSubject.RecordingTarget.language_system,
                                     recording_type=ArtificialSubject.RecordingType.fMRI)
        representations = model.digest_text(text)['neural']
        assert len(representations['presentation']) == 4
        np.testing.assert_array_equal(representations['stimulus'], text)
        assert len(representations['neuroid']) == 3

    def test_one_text_two_targets(self):
        model = GensimKeyedVectorsSubject(
            identifier='dummy', weights_file=Path(__file__).parent / 'mini_embeddings.word2vec', vector_size=3)
        text = 'the quick brown fox'
        model.start_neural_recording(
            recording_target=ArtificialSubject.RecordingTarget.language_system_left_hemisphere,
            recording_type=ArtificialSubject.RecordingType.fMRI)
        model.start_neural_recording(
            recording_target=ArtificialSubject.RecordingTarget.language_system_right_hemisphere,
            recording_type=ArtificialSubject.RecordingType.fMRI)
        representations = model.digest_text(text)['neural']
        assert len(representations['presentation']) == 1
        assert representations['stimulus'].squeeze() == text
        assert len(representations['neuroid']) == 3 * 2
        assert set(representations['recording_target'].values) == {
            ArtificialSubject.RecordingTarget.language_system_left_hemisphere,
            ArtificialSubject.RecordingTarget.language_system_right_hemisphere}


@pytest.fixture(scope='module', autouse=True)
def _random_embedding_stays_loadable():
    """After the tests of this file, a load of the plugin finds its registrations."""
    yield
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('BS_INSTALL_DEPENDENCIES', 'no')
        import_plugin('brainscore_language', 'models', 'randomembedding-100')
    assert {'randomembedding-100', 'randomembedding-1600'} <= set(model_registry)


class _AbsentGensim:
    """An import finder that answers for gensim as Python does when the package is not installed."""

    def find_spec(self, name, path=None, target=None):
        if name == 'gensim':
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


class TestWithoutGensim:
    @pytest.fixture(autouse=True)
    def _no_gensim(self, monkeypatch):
        for name in [name for name in sys.modules if name.split('.')[0] == 'gensim']:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(sys, 'meta_path', [_AbsentGensim(), *sys.meta_path])

    def test_random_embedding_loads_and_answers(self, monkeypatch, forget_modules):
        plugin = 'brainscore_language.models.random_embedding'
        forget_modules(plugin, embedding.__name__)  # import both again, without gensim
        monkeypatch.setitem(model_registry, 'randomembedding-100', None)
        monkeypatch.setitem(model_registry, 'randomembedding-1600', None)
        importlib.import_module(plugin)
        model = model_registry['randomembedding-100']()
        model.start_neural_recording(recording_target=ArtificialSubject.RecordingTarget.language_system,
                                     recording_type=ArtificialSubject.RecordingType.fMRI)
        representations = model.digest_text(['the quick', 'fox'])['neural']
        assert representations.shape == (2, 100)

    def test_lookup_table_names_the_extra(self):
        with pytest.raises(ModuleNotFoundError, match="extra 'embedding'") as error:
            GensimKeyedVectorsSubject(
                identifier='dummy', weights_file=Path(__file__).parent / 'mini_embeddings.word2vec', vector_size=3)
        assert error.value.name == 'gensim'

    def test_glove_names_the_extra_before_the_download(self, monkeypatch, tmp_path):
        from brainscore_language.models.glove import model as glove_plugin
        downloads = []

        def download(url, filename):
            downloads.append(url)
            raise OSError('no download in a test')

        monkeypatch.setattr(glove_plugin, '__file__', str(tmp_path / 'model.py'))  # a folder without weights
        monkeypatch.setattr(glove_plugin, 'urlretrieve', download)
        with pytest.raises(ModuleNotFoundError, match="extra 'embedding'") as error:
            glove_plugin.glove('glove.840B.300d', dimensions=300)
        assert error.value.name == 'gensim'
        assert downloads == []

    def test_absent_dependency_of_gensim_keeps_its_own_error(self, monkeypatch):
        broken = types.ModuleType('gensim')
        broken.__path__ = []  # a package without the module that the import needs
        monkeypatch.setitem(sys.modules, 'gensim', broken)
        with pytest.raises(ModuleNotFoundError, match='gensim.models'):
            embedding._keyed_vectors()


class TestPunctuation:
    def test_removes_dot_at_end(self):
        assert remove_punctuation('word.') == 'word'

    def test_removes_dot_middle(self):
        assert remove_punctuation('wor.d') == 'word'

    def test_removes_comma_at_end(self):
        assert remove_punctuation('word,') == 'word'

    def test_removes_colon_at_end(self):
        assert remove_punctuation('word:') == 'word'

    def test_removes_questionmark_at_end(self):
        assert remove_punctuation('word?') == 'word'

    def test_removes_exclamationmark_at_end(self):
        assert remove_punctuation('word!') == 'word'

    def test_not_removes_dash(self):
        assert remove_punctuation('wo-rd') == 'wo-rd'

    def test_not_removes_apostrophe(self):
        assert remove_punctuation("they're") == "they're"
