import pytest

from brainscore_language import load_model, model_registry


def test_registration():
    __import__("brainscore_language.models.llada8b")
    assert "llada-8b-base" in model_registry


@pytest.mark.memory_intense
def test_load_model():
    model = load_model("llada-8b-base")
    # Brain-Score's loader sets ``model.identifier`` to the registered string.
    assert model.identifier == "llada-8b-base"


def test_refuses_transformers_5(monkeypatch):
    import transformers
    from brainscore_language.models.llada8b.subject import LLaDA8BSubject

    monkeypatch.setattr(transformers, "__version__", "5.27.1")
    with pytest.raises(RuntimeError, match="needs transformers below 5; transformers 5.27.1"):
        LLaDA8BSubject()
