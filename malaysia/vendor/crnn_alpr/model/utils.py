from __future__ import annotations

import collections.abc
import itertools

import numpy as np
import torch


class StrLabelConverter:
    def __init__(self, alphabet: str, ignore_case: bool = True) -> None:
        self.ignore_case = ignore_case
        if self.ignore_case:
            alphabet = alphabet.lower()
        self.alphabet = alphabet + "-"
        self.mapping = {char: index + 1 for index, char in enumerate(alphabet)}

    def encode(self, text):
        if isinstance(text, str):
            encoded = [self.mapping[char.lower() if self.ignore_case else char] for char in text]
            return torch.IntTensor(encoded), torch.IntTensor([len(encoded)])
        if isinstance(text, collections.abc.Iterable):
            lengths = [len(item) for item in text]
            flat_text = "".join(text)
            encoded, _ = self.encode(flat_text)
            return encoded, torch.IntTensor(lengths)
        raise TypeError("Unsupported input type for encode")

    def decode(self, tensor: torch.IntTensor, length: torch.IntTensor, raw: bool = False):
        if length.numel() == 1:
            target_length = int(length[0])
            assert tensor.numel() == target_length, "tensor length mismatch"
            if raw:
                return "".join(self.alphabet[index - 1] for index in tensor)
            chars = []
            for index in range(target_length):
                value = int(tensor[index])
                if value != 0 and not (index > 0 and tensor[index - 1] == tensor[index]):
                    chars.append(self.alphabet[value - 1])
            return "".join(chars)

        texts = []
        start = 0
        for item_length in length:
            value = int(item_length)
            texts.append(self.decode(tensor[start : start + value], torch.IntTensor([value]), raw=raw))
            start += value
        return texts


def max_idx(matrix: np.ndarray) -> list[tuple[int, int]]:
    indices = np.where(matrix == matrix.max())
    return list(zip(indices[0], indices[1]))


def dup_argmax_idx(matrix: np.ndarray) -> list[int]:
    duplicate_columns: list[int] = []
    first_occurrence_idx = 0
    first_occurrence_argmax = 0

    for column_index, argmax in enumerate(matrix.argmax(0)):
        if argmax != 0:
            if argmax == first_occurrence_argmax:
                duplicate_columns.extend([first_occurrence_idx, column_index])
                first_occurrence_idx = 0
                first_occurrence_argmax = 0
            else:
                first_occurrence_idx = column_index
                first_occurrence_argmax = argmax

    return duplicate_columns


def pred_conf(output_matrix: np.ndarray, num_top_results: int):
    np.seterr(divide="ignore")

    working = output_matrix.copy()
    sequences = []
    sequence_activations = []
    logits_sum = np.exp(working).sum(axis=0, dtype="f")

    top_sequence = list(working.argmax(0))
    sequences.append(top_sequence)

    empty_columns = np.where(working.argmax(0) == 0)[0].tolist()
    duplicate_columns = dup_argmax_idx(working)
    working[:, empty_columns + duplicate_columns] = -np.inf

    top_activations = []
    for column, argmax in enumerate(top_sequence):
        if np.isfinite(working[argmax, column]):
            top_activations.append(working[argmax, column])
            working[argmax, column] = -np.inf
        else:
            top_activations.append(np.nan)
    sequence_activations.append(top_activations)

    for top_n_result in range(1, num_top_results):
        if np.all(~np.isfinite(working)):
            break
        coordinates = max_idx(working)
        for argmax, column in coordinates:
            next_sequence = sequences[-1].copy()
            next_activations = sequence_activations[-1].copy()
            next_sequence[column] = argmax
            next_activations[column] = working[argmax, column]
            sequences.append(next_sequence)
            sequence_activations.append(next_activations)
            working[(argmax, column)] = -np.inf
        if len(sequences) >= num_top_results:
            break

    logits = np.exp(sequence_activations)
    probabilities = np.divide(logits, logits_sum)
    probabilities[np.isinf(probabilities)] = np.nan
    if np.all(np.isnan(probabilities)):
        total_probabilities = np.zeros(len(sequences))
    else:
        total_probabilities = np.nanprod(probabilities, axis=1)
        total_probabilities[total_probabilities > 1] = 1

    return list(itertools.islice(zip(np.asarray(sequences), total_probabilities), num_top_results))
