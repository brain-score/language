import pytest
import torch
from types import SimpleNamespace

import numpy as np
from transformers import BatchEncoding

from brainscore_language import ArtificialSubject, load_model, model_registry


@pytest.fixture(autouse=True, scope="session")
def set_hf_token():
    """LLaDA is public; checkpoint-free tests need no gated-model credentials."""


@pytest.fixture
def fake_subject():
    from .subject import LAYER, LLaDA8BSubject

    class Tokenizer:
        def __call__(self, text, *, add_special_tokens, truncation=True, **kwargs):
            ids = [ord(character) for character in text]
            if not kwargs.get("return_offsets_mapping"):
                return {"input_ids": ids}
            if truncation:
                ids = ids[:8]
            offsets = [[index, index + 1] for index in range(len(ids))]
            return BatchEncoding({
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                "offset_mapping": torch.tensor([offsets]),
            })

    class Model:
        config = SimpleNamespace(mask_token_id=127, max_sequence_length=8)

        def __init__(self):
            self.calls = []
            self.model = self

        def __call__(self, *, input_ids, last_logits_only=False, **kwargs):
            self.calls.append(input_ids.clone())
            hidden = input_ids.float()[..., None]
            return SimpleNamespace(
                logits=torch.zeros((1, 1, 128)),
                hidden_states=tuple(hidden for _ in range(LAYER + 1)),
            )

    subject = LLaDA8BSubject.__new__(LLaDA8BSubject)
    subject.tokenizer, subject.model = Tokenizer(), Model()
    subject.input_device = torch.device("cpu")
    subject._recording = None
    subject._behavioral_task = None
    subject._cache = {}
    return subject


def test_joint_outputs_preserve_each_protocol_context(fake_subject):
    texts = ["a", ",", "b"]
    fake_subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    behavior_only = fake_subject.digest_text(texts)["behavior"]
    fake_subject._behavioral_task = None
    fake_subject.start_neural_recording(
        ArtificialSubject.RecordingTarget.language_system,
        ArtificialSubject.RecordingType.fMRI,
    )
    neural_only = fake_subject.digest_text(texts)["neural"]
    fake_subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    joint = fake_subject.digest_text(texts)

    assert behavior_only.coords["context"].values.tolist() == ["a", "a,", "a, b"]
    assert neural_only.coords["context"].values.tolist() == ["a", "a ,", "a , b"]
    assert joint["behavior"].identical(behavior_only)
    assert joint["neural"].identical(neural_only)


def test_neural_context_limit_rejects_truncation_before_model_call(fake_subject):
    value, context = fake_subject._current_representation(["a" * 8])
    np.testing.assert_array_equal(value, [ord("a")])
    assert context == "a" * 8
    fake_subject.model.calls.clear()
    with pytest.raises(ValueError, match="context window"):
        fake_subject._current_representation(["a" * 9])
    assert fake_subject.model.calls == []


def test_registration():
    __import__("brainscore_language.models.llada8b")
    assert "llada-8b-base" in model_registry


@pytest.mark.memory_intense
def test_load_model():
    model = load_model("llada-8b-base")
    # Brain-Score's loader sets ``model.identifier`` to the registered string.
    assert model.identifier == "llada-8b-base"


@pytest.mark.memory_intense
def test_checkpoint_behavior_matches_full_logits():
    subject = load_model("llada-8b-base")
    prefix = subject.tokenizer("one", add_special_tokens=True)["input_ids"]
    targets = subject.tokenizer(" two", add_special_tokens=False)["input_ids"]
    expected = 0.0
    with torch.inference_mode():
        for index, target in enumerate(targets):
            query = torch.tensor(
                [prefix + targets[:index] + [subject.model.config.mask_token_id]],
                device=subject.input_device,
            )
            logits = subject.model(input_ids=query, use_cache=False).logits[0, -1].float()
            expected -= torch.log_softmax(logits, dim=-1)[target].item() / np.log(2)
    actual, _ = subject._part_surprisal(["one", "two"])
    assert actual == pytest.approx(expected, abs=0.01)


def test_reading_times_hide_current_part_and_allow_blank_regions():
    from brainscore_language.models.llada8b.subject import LLaDA8BSubject

    class Tokenizer:
        def __call__(self, text, *, add_special_tokens):
            del add_special_tokens
            return {"input_ids": [{"a": 1, "b": 2, " ": 3}[c] for c in text]}

    class Model:
        config = type("Config", (), {"mask_token_id": 9, "max_sequence_length": 16})()

        def __init__(self):
            self.seen = []
            self.model = self

        def __call__(self, *, input_ids, last_logits_only):
            assert last_logits_only is True
            self.seen.append(input_ids.tolist()[0])
            logits = torch.zeros((1, input_ids.shape[1], 10))
            return type("Output", (), {"logits": logits})()

    subject = LLaDA8BSubject.__new__(LLaDA8BSubject)
    subject.tokenizer, subject.model = Tokenizer(), Model()
    subject.input_device = torch.device("cpu")
    subject._recording = None
    subject._behavioral_task = None
    subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    output = subject.digest_text(["a", "b", ""])
    assert output["behavior"].shape == (3,)
    assert output["behavior"].values[2] == 0
    assert output["neural"] is None
    # The toy tokenizer splits the leading space and the target letter.
    assert subject.model.seen == [[9], [1, 9], [1, 3, 9]]
    subject.model.seen.clear()
    subject.digest_text(["a", "", "b"])
    with_empty = list(subject.model.seen)
    subject.model.seen.clear()
    subject.digest_text(["a", "b"])
    assert subject.model.seen == with_empty
