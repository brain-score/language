"""The output of the Earley parser model, with stand-ins for nltk and for the parser: nltk is a plugin requirement."""
import sys
import types

import numpy as np
import pytest

from brainscore_language.artificial_subject import ArtificialSubject

NLTK_MODULES = ['nltk', 'nltk.grammar', 'nltk.corpus', 'nltk.corpus.reader', 'nltk.parse', 'nltk.parse.pchart',
                'nltk.parse.chart']
PLUGIN = 'brainscore_language.models.earley_parser'


class _StandIn(types.ModuleType):
    """A module that has a class for each name that the plugin imports."""
    __path__ = []

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return type(name, (), {'__init__': lambda self, *args, **kwargs: None})


class _Grammar:
    def productions(self, rhs):
        return [rhs]


class _Chart:
    def __init__(self, edges=()):
        self.edges = list(edges)

    def select(self, **kwargs):
        return self.edges


@pytest.fixture
def subject(monkeypatch):
    from brainscore_language import model_registry
    monkeypatch.setitem(model_registry, 'earley-parser-minivocab', None)  # the import registers; undone at the end
    for name in NLTK_MODULES:
        monkeypatch.setitem(sys.modules, name, _StandIn(name))
    for name in (PLUGIN, f'{PLUGIN}.parser', f'{PLUGIN}.utils'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from brainscore_language.models.earley_parser.parser import EarleyParserSubject
    monkeypatch.setattr(EarleyParserSubject, 'create_grammar', lambda self, **kwargs: None)
    subject = EarleyParserSubject()
    subject.grammar = _Grammar()
    subject.parser = types.SimpleNamespace(chart_parse=lambda tokens: _Chart())
    yield subject
    for name in (PLUGIN, f'{PLUGIN}.parser', f'{PLUGIN}.utils'):
        sys.modules.pop(name, None)  # the next import takes the real nltk


def test_unparseable_prefix_has_infinite_surprisal(subject):
    surprisal = subject.estimate_reading_times(_Chart(), start=0, end=1)
    assert isinstance(surprisal, float) and surprisal == np.inf


@pytest.mark.parametrize('task, values', [
    (ArtificialSubject.Task.reading_times, [1.5, np.inf, 0.25]),
    (ArtificialSubject.Task.next_word, ['saw', '<unk>', 'telescope']),
])
def test_parts_are_merged_in_order(subject, task, values):
    subject.start_behavioral_task(task)
    answers = iter(values)
    subject.output_to_behavior = lambda chart, start, end: next(answers)
    behavior = subject.digest_text(['the man', 'saw', 'a dog'])['behavior']
    assert type(behavior).__name__ == 'BehavioralAssembly'
    assert behavior.dims == ('presentation',)
    assert behavior.values.tolist() == values
    assert behavior['stimulus'].values.tolist() == ['the man', 'saw', 'a dog']
    assert behavior['context'].values.tolist() == ['the man', 'the man saw', 'the man saw a dog']
    assert behavior['part_number'].values.tolist() == [0, 1, 2]


def test_one_part(subject):
    subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    subject.output_to_behavior = lambda chart, start, end: 2.
    behavior = subject.digest_text('the man')['behavior']
    assert behavior.values.tolist() == [2.] and behavior['stimulus'].values.tolist() == ['the man']
