from collections import OrderedDict

import functools
import logging
import numpy as np
import re
import torch
import xarray as xr
from numpy.core import defchararray
from torch.utils.hooks import RemovableHandle
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding, DynamicCache
from transformers.modeling_outputs import CausalLMOutput
from typing import Union, List, Tuple, Dict, Callable

from brainscore_core.supported_data_standards.brainio.assemblies import DataAssembly, NeuroidAssembly, BehavioralAssembly
from brainscore_language.artificial_subject import ArtificialSubject
from brainscore_language.model_helpers.preprocessing import prepare_context
from brainscore_language.utils import fullname
from brainscore_language.model_helpers.localize import localize_fedorenko2010



def slice_kv_cache(past_kv, keep):
    """Keep only the most recent ``keep`` positions of a key/value cache.

    transformers has moved this API twice, which is the only reason the package
    was pinned below 5.0:

    - ``< 4.36``  the cache is a plain tuple of ``(key, value)`` pairs
    - ``4.x``     ``DynamicCache`` with ``to_legacy_cache`` / ``from_legacy_cache``
    - ``>= 5``    per-layer objects exposing ``.keys`` / ``.values``; the legacy
                  round-trip was removed

    All three are handled by shape, so the sliding-window path no longer pins a
    transformers major version. Note this drops the *oldest* positions, which is
    not what ``Cache.crop`` does — that keeps the oldest — so the built-in is not
    a substitute.
    """
    def trim(tensor):
        return tensor[:, :, -keep:, :]

    if isinstance(past_kv, tuple):                       # pre-4.36 tuple format
        return tuple((trim(k), trim(v)) for k, v in past_kv)

    layers = getattr(past_kv, 'layers', None)
    if layers is not None:                               # transformers >= 5
        for layer in layers:
            layer.keys = trim(layer.keys)
            layer.values = trim(layer.values)
        return past_kv

    if hasattr(past_kv, 'to_legacy_cache'):              # transformers 4.x
        sliced = tuple((trim(k), trim(v)) for k, v in past_kv.to_legacy_cache())
        return type(past_kv).from_legacy_cache(sliced)

    if hasattr(past_kv, 'key_cache'):                    # 4.x internals fallback
        past_kv.key_cache = [trim(k) for k in past_kv.key_cache]
        past_kv.value_cache = [trim(v) for v in past_kv.value_cache]
        return past_kv

    raise TypeError(
        f"cannot slide a KV cache of type {type(past_kv).__name__}; "
        f"no known transformers cache API is present")


class HuggingfaceSubject(ArtificialSubject):
    def __init__(
            self,
            model_id: str,
            region_layer_mapping: dict,
            model=None,
            tokenizer=None,
            use_localizer=False,
            localizer_kwargs=None,
            task_heads: Union[None, Dict[ArtificialSubject.Task, Callable]] = None,
    ):
        """
            :param model_id: the model id i.e. name
            :param region_layer_mapping: commit which layers correspond to which regions.
                This can be left empty, but the model will not be able to be tested on neural benchmarks
            :param model: the model to run inference from. Using `AutoModelForCausalLM.from_pretrained` if `None`.
            :param tokenizer: the model's associated tokenizer. Using `AutoTokenizer.from_pretrained` if `None`.
            :param task_heads: a mapping from one or multiple tasks
                (:class:`~brainscore_language.artificial_subject.ArtificialSubject.Task`) to a function outputting the
                requested task output, given the basemodel's base output
                (:class:`~transformers.modeling_outputs.CausalLMOutput`).
        """
        self._logger = logging.getLogger(fullname(self))
        self.model_id = model_id
        self.use_localizer = use_localizer
        self.region_layer_mapping = region_layer_mapping

        multi_gpu = (model is None
                     and torch.cuda.is_available()
                     and torch.cuda.device_count() > 1)

        if model is not None:
            self.basemodel = model
        elif multi_gpu:
            self.basemodel = AutoModelForCausalLM.from_pretrained(
                self.model_id, low_cpu_mem_usage=True, device_map='auto', use_safetensors=True)
        else:
            self.basemodel = AutoModelForCausalLM.from_pretrained(
                self.model_id, low_cpu_mem_usage=True, use_safetensors=True)

        if multi_gpu:
            # With device_map='auto', model is split across GPUs. Inputs must go to
            # the embedding layer's device, not cuda:0.
            self.device = self.basemodel.get_input_embeddings().weight.device
            self._logger.info(f"Using device_map='auto' across {torch.cuda.device_count()} GPUs")
            print(f"Using device_map='auto' across {torch.cuda.device_count()} GPUs")
        elif torch.backends.mps.is_available():
            self.device = 'mps'
            self.basemodel.to(self.device)
        elif torch.cuda.is_available():
            self.device = 'cuda'
            self.basemodel.to(self.device)
        else:
            self.device = 'cpu'
        self._logger.info(f"Using device: {self.device}")
        print(f"Using device: {self.device}")
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(self.model_id,
                                                                                               truncation_side='left')
        self.current_tokens = None  # keep track of current tokens
        self._tokenizer_returns_overflow: Union[None, bool] = None
        """ whether the tokenizer can return overflowing tokens. `None` initially before inferring tokenizer type """

        self.neural_recordings: List[Tuple] = []  # list of `(recording_target, recording_type)` tuples to record
        self.behavioral_task: Union[None, ArtificialSubject.Task] = None
        task_mapping_default = {
            ArtificialSubject.Task.next_word: self.predict_next_word,
            ArtificialSubject.Task.reading_times: self.estimate_reading_times,
        }
        self.task_function_mapping_dict = {**task_mapping_default, **task_heads} if task_heads else task_mapping_default

        if self.use_localizer:
            layer_names = region_layer_mapping["language_system"]
            self.language_mask = localize_fedorenko2010(model_id=self.model_id, 
                model=self.basemodel, 
                tokenizer=self.tokenizer, 
                layer_names=layer_names,
                top_k=localizer_kwargs["top_k"],
                batch_size=localizer_kwargs["batch_size"],
                hidden_dim=localizer_kwargs["hidden_dim"],
                device=self.device
            ).flatten()

    def identifier(self):
        return self.model_id

    def start_behavioral_task(self, task: ArtificialSubject.Task):
        self.behavioral_task = task
        self.output_to_behavior = self.task_function_mapping_dict[task]

    def start_neural_recording(self,
                               recording_target: ArtificialSubject.RecordingTarget,
                               recording_type: ArtificialSubject.RecordingType):
        self.neural_recordings.append((recording_target, recording_type))

    def digest_text(self, text: Union[str, List[str]]) -> Dict[str, DataAssembly]:
        """
        :param text: the text to be used for inference e.g. "the quick brown fox"
        :return: assembly of either behavioral output or internal neural representations
        """

        if type(text) == str:
            text = [text]

        output = {'behavior': [], 'neural': []}
        number_of_tokens = 0

        # Preserve upstream neural extraction: cached and full-context FP32
        # execution can differ even when mathematically equivalent.
        _use_kv = self.behavioral_task is not None and not self.neural_recordings
        _past_kv = None
        _last_logit = None  # last-position logit from previous step, shape [1, 1, vocab]

        text_iterator = tqdm(text, desc='digest text') if len(text) > 100 else text  # show progress bar if many parts
        for part_number, text_part in enumerate(text_iterator):
            # prepare string representation of context
            context = prepare_context(text[:part_number + 1])
            context_tokens, number_of_tokens = self._tokenize(context, number_of_tokens)

            # prepare recording hooks
            hooks, layer_representations = self._setup_hooks()

            # run and remove hooks
            with torch.no_grad():
                if _use_kv and _past_kv is not None:
                    # Slide the KV cache if adding new tokens would exceed the model's context window.
                    # Drop the oldest entries so the cache stays at max_position_embeddings - new_len,
                    # keeping attention map size constant at O(max_len) forever.
                    _max_len = getattr(self.basemodel.config, 'max_position_embeddings', None)
                    _past_len = _past_kv.get_seq_length() if hasattr(_past_kv, 'get_seq_length') \
                        else _past_kv[0][0].shape[2]
                    _new_len = self.current_tokens['input_ids'].shape[1]
                    if _max_len is not None and _past_len + _new_len > _max_len:
                        _past_kv = slice_kv_cache(_past_kv, _max_len - _new_len)

                if _use_kv and _past_kv is not None:
                    # Feed only new tokens; the KV cache covers the prefix
                    new_tok = {k: v.to(self.device) for k, v in self.current_tokens.items()}
                    # Attention mask must span past + new tokens
                    past_len = _past_kv.get_seq_length() if hasattr(_past_kv, 'get_seq_length') \
                        else _past_kv[0][0].shape[2]
                    new_len = new_tok['input_ids'].shape[1]
                    new_tok['attention_mask'] = torch.ones(
                        1, past_len + new_len, dtype=torch.long, device=self.device)
                    base_output = self.basemodel(**new_tok, past_key_values=_past_kv, use_cache=True)
                    # Prepend last step's final logit so estimate_reading_times slicing is unchanged:
                    # it expects logits[-new_len-1:-1], which needs the "bridge" logit from prior context
                    base_output.logits = torch.cat(
                        [_last_logit.to(base_output.logits.device), base_output.logits], dim=1)
                else:
                    base_output = self.basemodel(**context_tokens, use_cache=_use_kv)

            # Update KV cache state after each step
            if _use_kv:
                _past_kv = base_output.past_key_values
                _last_logit = base_output.logits[:, -1:, :].detach()

            for hook in hooks:
                hook.remove()

            # format output
            stimuli_coords = {
                'stimulus': ('presentation', [text_part]),
                'context': ('presentation', [context]),
                'part_number': ('presentation', [part_number]),
            }
            if self.behavioral_task:
                behavioral_output = self.output_to_behavior(base_output=base_output)
                behavior = BehavioralAssembly(
                    [behavioral_output],
                    coords=stimuli_coords,
                    dims=['presentation']
                )
                output['behavior'].append(behavior)
            if self.neural_recordings:
                representations = self.output_to_representations(layer_representations, stimuli_coords=stimuli_coords)
                output['neural'].append(representations)

        # merge over text parts
        self._logger.debug("Merging outputs")
        output['behavior'] = xr.concat(output['behavior'], dim='presentation', coords='different', compat='equals',
                                       join='outer').sortby('part_number') \
            if output['behavior'] else None
        output['neural'] = xr.concat(output['neural'], dim='presentation', coords='different', compat='equals',
                                     join='outer').sortby('part_number') \
            if output['neural'] else None
        
        if self.neural_recordings and self.use_localizer:
            num_presentations = output['neural'].data.shape[0]
            output['neural-mask'] = output['neural'].copy()
            output['neural-mask'].data = np.repeat(self.language_mask[np.newaxis,:], num_presentations, axis=0)
            output['neural'] = output['neural'].where(output['neural-mask'], drop=True)
                    
        return output

    def _prepare_context(self, context_parts):
        """
        Prepare a single string representation of a (possibly partial) input context
        for the model.
        """
        # Drop empty parts.
        context_parts = [part for part in context_parts if part != ""]

        context = ' '.join(context_parts)

        # Remove erroneous spaces before punctuation.
        context = re.sub(r'\s+([.,!?;:])', r'\1', context)

        return context

    def _tokenize(self, context, num_previous_context_tokens: int) -> Tuple[BatchEncoding, int]:
        """
        Tokenizes the context, keeping track of the newly added tokens in `self.current_tokens`
        """
        tokenizer_kwargs = dict()
        if self._tokenizer_returns_overflow is None:  # first attempt of tokenizing, figure out which kwargs to use
            try:
                # First try method for 'older' tokenizers such as `GPT2TokenizerFast` that are not capable of
                # returning overflowing tokens directly. Try this first because this method will fail for
                # 'newer' tokenizers whereas the 'newer' method might work for some inputs, but will fail eventually.
                self._tokenizer_returns_overflow = False
                result = self._tokenize_overflow_aware(context, num_previous_context_tokens)
            except ValueError:
                self._tokenizer_returns_overflow = True
                result = self._tokenize_overflow_aware(context, num_previous_context_tokens)
            self._logger.debug(f"Using tokenizer_returns_overflow={self._tokenizer_returns_overflow}")
            return result

        # tokenization method has already been set at this point, do not change anymore
        return self._tokenize_overflow_aware(context, num_previous_context_tokens)

    def _tokenize_overflow_aware(self, context, num_previous_context_tokens: int) -> Tuple[BatchEncoding, int]:
        context_tokens = self.tokenizer(context, truncation=True, return_tensors="pt",
                                        return_overflowing_tokens=self._tokenizer_returns_overflow)

        # keep track of tokens in current `text_part`
        num_overflowing = 0
        if self._tokenizer_returns_overflow and getattr(context_tokens, 'overflowing_tokens', None) is not None:
            overflowing_encoding = np.array(context_tokens.overflowing_tokens)
            num_overflowing = sum(len(overflow) for overflow in overflowing_encoding)
        elif not self._tokenizer_returns_overflow:  # 'older' gpt-style tokenizers, e.g. `GPT2TokenizerFast`
            overflowing_encoding: list = np.array(context_tokens.encodings).item().overflowing
            num_overflowing = 0 if not overflowing_encoding else sum(len(overflow) for overflow in overflowing_encoding)

        self.current_tokens = {key: value[..., num_previous_context_tokens - num_overflowing:]
                               for key, value in context_tokens.items()}
        num_new_context_tokens = context_tokens['input_ids'].shape[-1] + num_overflowing
        if getattr(context_tokens, 'overflowing_tokens', None) is not None:
            context_tokens.pop('overflowing_tokens')
        if 'num_truncated_tokens' in context_tokens:
            context_tokens.pop('num_truncated_tokens')
        if 'overflow_to_sample_mapping' in context_tokens:
            context_tokens.pop('overflow_to_sample_mapping')
        context_tokens.to(self.device)
        return context_tokens, num_new_context_tokens

    def _setup_hooks(self):
        """ set up the hooks for recording internal neural activity from the model (aka layer activations) """
        hooks = []
        layer_representations = OrderedDict()
        for (recording_target, recording_type) in self.neural_recordings:
            layer_names = self.region_layer_mapping[recording_target]
            if type(layer_names) == str:
                layer_names = [layer_names]

            for layer_idx, layer_name in enumerate(layer_names):
                layer = self._get_layer(layer_name)
                hook = self._register_hook(layer, key=(f"{recording_target}.{layer_idx}", recording_type, layer_name),
                                        target_dict=layer_representations)
                hooks.append(hook)

        return hooks, layer_representations

    def output_to_representations(self, layer_representations: Dict[Tuple[str, str, str], np.ndarray], stimuli_coords):
        representation_values = np.concatenate([
            # Choose to use last token (-1) of values[batch, token, unit] to represent passage.
            self._tensor_to_numpy(values[:, -1:, :].squeeze(0)) for values in layer_representations.values()],
            axis=-1)  # concatenate along neuron axis
        neuroid_coords = {
            'layer': ('neuroid', np.concatenate([[layer] * values.shape[-1]
                                                 for (recording_target, recording_type, layer), values
                                                 in layer_representations.items()])),
            'region': ('neuroid', np.concatenate([[recording_target] * values.shape[-1]
                                                  for (recording_target, recording_type, layer), values
                                                  in layer_representations.items()])),
            'recording_type': ('neuroid', np.concatenate([[recording_type] * values.shape[-1]
                                                          for (recording_target, recording_type, layer), values
                                                          in layer_representations.items()])),
            'neuron_number_in_layer': ('neuroid', np.concatenate(
                [np.arange(values.shape[-1]) for values in layer_representations.values()])),
        }
        neuroid_coords['neuroid_id'] = 'neuroid', functools.reduce(defchararray.add, [
            neuroid_coords['layer'][1], '--', neuroid_coords['neuron_number_in_layer'][1].astype(str)])
        representations = NeuroidAssembly(
            representation_values,
            coords={**stimuli_coords, **neuroid_coords},
            dims=['presentation', 'neuroid'])
        return representations

    def estimate_reading_times(self, base_output: CausalLMOutput):
        """
        :param base_output: the neural network's output
        :return: surprisal (in bits) as a proxy for reading times, following Smith & Levy 2013
            (https://www.sciencedirect.com/science/article/pii/S0010027713000413)
        """
        import torch.nn.functional as F
        # `base_output.logits` is (batch_size, sequence_length, vocab_size)
        logits = base_output.logits.squeeze(dim=0)

        FIRST_TOKEN_READING_TIME = np.nan
        if logits.shape[0] <= 1:  # sequence_length indicates we have only seen single word
            # since we have no context, we can't predict the next word
            # attempt to resolve by assuming a fixed reading time for the first word
            return FIRST_TOKEN_READING_TIME

        # get expectation (logits), shifted left by 1
        predicted_logits = logits[-self.current_tokens['input_ids'].shape[-1] - 1: - 1, :].contiguous()
        actual_tokens = self.current_tokens['input_ids'].squeeze(dim=0).contiguous()
        if actual_tokens.shape[0] == predicted_logits.shape[0] + 1:  # multiple tokens for first model input
            actual_tokens = actual_tokens[1:]  # we have no prior context to predict the 0th token
        # With device_map='auto', logits can be on a different GPU than inputs; ensure same device for cross_entropy
        actual_tokens = actual_tokens.to(predicted_logits.device)

        # assume that reading time is additive, i.e. reading time of multiple tokens is
        # the sum of the surprisals of each individual token.
        # Note that this implementation similarly sums over the surprisal of multiple words,
        # e.g. for the surprisal of an entire sentence.
        cross_entropy = F.cross_entropy(predicted_logits, actual_tokens, reduction='sum') / np.log(2)
        return cross_entropy.to('cpu')

    def predict_next_word(self, base_output: CausalLMOutput):
        """
        :param base_output: the neural network's output
        :return: predicted next word
        """

        logits = base_output.logits
        pred_id = torch.argmax(logits, axis=2).squeeze()
        # Note that this is currently only predicting the next *token* which might not always be entire words.
        last_model_token_inference = pred_id[-1].tolist() if len(pred_id.size()) > 0 else pred_id.item()
        next_word = self.tokenizer.decode(last_model_token_inference)
        # `next_word` often includes a space ` ` in front of the actual word. Since the task already tells us to output
        # a word, we can strip the space.
        # Note that the model might also predict a token completing the current word, e.g. `fox` -> `es` (`foxes`),
        # this is not caught in the current implementation.
        next_word = next_word.strip()
        return next_word

    def _get_layer(self, layer_name: str) -> torch.nn.Module:
        SUBMODULE_SEPARATOR = '.'

        module = self.basemodel
        for part in layer_name.split(SUBMODULE_SEPARATOR):
            module = module._modules.get(part)
            assert module is not None, f"No submodule found for layer {layer_name}, at part {part}"
        return module

    def _register_hook(self,
                       layer: torch.nn.Module,
                       key: Tuple[str, str, str],
                       target_dict: dict) -> RemovableHandle:
        # instantiate parameters to function defaults; otherwise they would change on next function call
        def hook_function(_layer: torch.nn.Module, _input, output: torch.Tensor, key=key):
            # fix for when taking out only the hidden state, this is different from dropout because of residual state
            # see:  https://github.com/huggingface/transformers/blob/c06d55564740ebdaaf866ffbbbabf8843b34df4b/src/transformers/models/gpt2/modeling_gpt2.py#L428
            output = output[0] if isinstance(output, (tuple, list)) else output
            target_dict[key] = output

        hook = layer.register_forward_hook(hook_function)
        return hook

    def _tensor_to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.float().cpu().data.numpy()
