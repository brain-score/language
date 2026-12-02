import pytest
import torch
from types import SimpleNamespace

from transformers import BatchEncoding

from brainscore_language import ArtificialSubject, load_model, model_registry


@pytest.fixture
def context_subject_factory():
    from .subject import LAYER, LLaDA8BSubject

    class Tokenizer:
        def __call__(self, text, *, add_special_tokens, **kwargs):
            ids = [ord(character) for character in text]
            if not kwargs.get("return_offsets_mapping"):
                return {"input_ids": ids}
            offsets = [[index, index + 1] for index in range(len(ids))]
            return BatchEncoding({
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                "offset_mapping": torch.tensor([offsets]),
            })

    class Model:
        config = SimpleNamespace(mask_token_id=127, max_sequence_length=32)

        def __init__(self):
            self.model = self

        def __call__(self, *, input_ids, last_logits_only=False, **kwargs):
            hidden = input_ids.float()[..., None]
            return SimpleNamespace(
                logits=torch.zeros((1, 1, 128)),
                hidden_states=tuple(hidden for _ in range(LAYER + 1)),
            )

    def make_subject():
        subject = LLaDA8BSubject.__new__(LLaDA8BSubject)
        subject.tokenizer, subject.model = Tokenizer(), Model()
        subject.input_device = torch.device("cpu")
        subject._recording = None
        subject._behavioral_task = None
        subject._cache = {}
        return subject

    return make_subject


@pytest.mark.parametrize("recording_type", [
    ArtificialSubject.RecordingType.fMRI,
    ArtificialSubject.RecordingType.ECoG,
])
@pytest.mark.parametrize("texts, neural_contexts, behavioral_contexts", [
    (["a", ",", "b"], ["a", "a ,", "a , b"], ["a", "a,", "a, b"]),
    ([" a ", " b , c "], ["a", "a b , c"], ["a", "a b, c"]),
    (["a", "b"], ["a", "a b"], ["a", "a b"]),
])
def test_joint_outputs_match_standalone_contexts(
        context_subject_factory, recording_type, texts, neural_contexts, behavioral_contexts):
    behavioral_subject = context_subject_factory()
    behavioral_subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    behavior_only = behavioral_subject.digest_text(texts)["behavior"]

    neural_subject = context_subject_factory()
    neural_subject.start_neural_recording(
        ArtificialSubject.RecordingTarget.language_system, recording_type)
    neural_only = neural_subject.digest_text(texts)["neural"]

    joint_subject = context_subject_factory()
    joint_subject.start_behavioral_task(ArtificialSubject.Task.reading_times)
    joint_subject.start_neural_recording(
        ArtificialSubject.RecordingTarget.language_system, recording_type)
    joint = joint_subject.digest_text(texts)

    assert behavior_only.coords["context"].values.tolist() == behavioral_contexts
    assert neural_only.coords["context"].values.tolist() == neural_contexts
    assert joint["behavior"].identical(behavior_only)
    assert joint["neural"].identical(neural_only)


def test_registration():
    __import__("brainscore_language.models.llada8b")
    assert "llada-8b-base" in model_registry


@pytest.mark.memory_intense
def test_load_model():
    model = load_model("llada-8b-base")
    # Brain-Score's loader sets ``model.identifier`` to the registered string.
    assert model.identifier == "llada-8b-base"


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
