"""The declared bounds accept the present and the new environment."""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).parents[1]
PROJECT = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']


def _requirement(lines, name):
    requirement, = [r for r in map(Requirement, lines) if r.name == name]
    return requirement


@pytest.mark.parametrize('name, accepted, refused', [
    ('numpy', ['1.26.4', '2.5.5'], ['1.25.2', '3.0.0']),
    ('pandas', ['2.3.3', '3.1.2'], ['2.2.3', '4.0.0']),
    ('pyarrow', ['25.0.1', '27.0.0'], []),
    ('datasets', ['2.21.0', '5.2.0'], []),
    ('scikit-learn', ['1.7.2'], ['1.6.1', '1.8.0']),
])
def test_dependency(name, accepted, refused):
    specifier = _requirement(PROJECT['dependencies'], name).specifier
    assert [version for version in accepted + refused if specifier.contains(version)] == accepted


def test_python():
    specifier = SpecifierSet(PROJECT['requires-python'])
    versions = ['3.10.14', '3.11.15', '3.12.0', '3.13.0', '3.14.11', '3.15.0']
    assert [version for version in versions if specifier.contains(version)] == versions[1:-1]


def test_wikitext_accepts_the_present_and_the_new_datasets():
    lines = (ROOT / 'brainscore_language/data/wikitext/requirements.txt').read_text().splitlines()
    specifier = _requirement(filter(None, lines), 'datasets').specifier
    assert specifier.contains('2.21.0') and specifier.contains('5.2.0') and not specifier.contains('1.18.4')


def test_gensim_is_optional():
    extras = PROJECT['optional-dependencies']
    assert 'gensim' not in [Requirement(line).name for line in PROJECT['dependencies']]
    assert _requirement(extras['embedding'], 'gensim').marker is None
    marker = _requirement(extras['test'], 'gensim').marker  # no wheel for Python 3.14
    assert marker.evaluate({'python_version': '3.11'}) and not marker.evaluate({'python_version': '3.14'})
