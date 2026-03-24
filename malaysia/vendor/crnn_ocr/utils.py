from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def ctc_best_path(matrix: np.ndarray, classes: str) -> str:
    blank_index = len(classes)
    last_max_index = matrix.shape[1]
    label = ""

    for time_step in range(matrix.shape[0]):
        max_index = int(np.argmax(matrix[time_step, :]))
        if max_index != last_max_index and max_index != blank_index:
            label += classes[max_index]
        last_max_index = max_index

    return label


@dataclass
class BeamEntry:
    pr_total: float = 0.0
    pr_non_blank: float = 0.0
    pr_blank: float = 0.0
    pr_text: float = 1.0
    lm_applied: bool = False
    labeling: tuple[int, ...] = field(default_factory=tuple)


@dataclass
class BeamState:
    entries: dict[tuple[int, ...], BeamEntry] = field(default_factory=dict)

    def normalize(self) -> None:
        for key, entry in self.entries.items():
            length = len(entry.labeling)
            entry.pr_text = entry.pr_text ** (1.0 / (length if length else 1.0))

    def sort(self) -> list[tuple[int, ...]]:
        beams = list(self.entries.values())
        ordered = sorted(beams, reverse=True, key=lambda beam: beam.pr_total * beam.pr_text)
        return [beam.labeling for beam in ordered]


def _add_beam(beam_state: BeamState, labeling: tuple[int, ...]) -> None:
    if labeling not in beam_state.entries:
        beam_state.entries[labeling] = BeamEntry()


def ctc_beam_search(
    matrix: np.ndarray,
    classes: str,
    beam_width: int = 25,
) -> str:
    blank_index = len(classes)
    max_time_steps, max_classes = matrix.shape

    last = BeamState()
    last.entries[()] = BeamEntry(pr_blank=1.0, pr_total=1.0, labeling=())

    for time_step in range(max_time_steps):
        current = BeamState()
        best_labelings = last.sort()[:beam_width]

        for labeling in best_labelings:
            pr_non_blank = 0.0
            if labeling:
                pr_non_blank = last.entries[labeling].pr_non_blank * matrix[time_step, labeling[-1]]

            pr_blank = last.entries[labeling].pr_total * matrix[time_step, blank_index]

            _add_beam(current, labeling)
            current_entry = current.entries[labeling]
            current_entry.labeling = labeling
            current_entry.pr_non_blank += pr_non_blank
            current_entry.pr_blank += pr_blank
            current_entry.pr_total += pr_blank + pr_non_blank
            current_entry.pr_text = last.entries[labeling].pr_text
            current_entry.lm_applied = True

            for class_index in range(max_classes - 1):
                new_labeling = labeling + (class_index,)
                if labeling and labeling[-1] == class_index:
                    pr_non_blank = matrix[time_step, class_index] * last.entries[labeling].pr_blank
                else:
                    pr_non_blank = matrix[time_step, class_index] * last.entries[labeling].pr_total

                _add_beam(current, new_labeling)
                new_entry = current.entries[new_labeling]
                new_entry.labeling = new_labeling
                new_entry.pr_non_blank += pr_non_blank
                new_entry.pr_total += pr_non_blank

        last = current

    last.normalize()
    best_labeling = last.sort()[0] if last.entries else ()
    return "".join(classes[index] for index in best_labeling)

