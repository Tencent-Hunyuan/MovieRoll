# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

"""The sampling prompt CSV that `movieroll.generate` and SFT's training-time sampling both read.

One row is one sample: `index`, an integer `seed`, and either a `prompt` column or event columns `event_1`,
`event_2`, ... (taken in numeric order, each framed by `global_content_prompt` / `global_quality_prompt` when
both exist; the video is split evenly across the events). An optional `input_image` column names an image
relative to the CSV's directory; an empty cell means text-to-video.
"""

import csv
import os
from dataclasses import dataclass

_UNSAFE_INDEX = ("", ".", "..")


@dataclass(frozen=True)
class PromptCsv:
    """The rows of one prompt CSV as parallel lists, plus what its header declared."""

    prompts: list
    seeds: list
    indexs: list
    csv_names: list
    event_prompts: list
    input_images: list
    event_cols: list
    has_input_image: bool


def _reject(path, line, message):
    raise ValueError(f"{path}:{line}: {message}")


def _qualified_parent(path):
    """The CSV's parent directory as one output-safe path component, so two runs cannot share it."""
    parent = os.path.normpath(os.path.dirname(os.path.abspath(path))).replace(":", "")
    return "_".join(part for part in parent.split(os.sep) if part) or "csv"


def csv_output_names(paths):
    """Map each CSV path to the ``(folder_name, file_name)`` its samples are written under.

    The folder starts as the CSV's immediate parent directory name -- readable, but ambiguous: two CSVs from
    different directories that happen to share that name would write to the same `samples/` folder. Any
    paths whose pair collides get the sanitized full parent path instead, so neither overwrites the other.
    """
    names = {}
    for path in paths:
        names.setdefault(
            path,
            (os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0]),
        )

    by_pair = {}
    for path, pair in names.items():
        by_pair.setdefault(pair, []).append(path)
    for pair, group in by_pair.items():
        if len(group) > 1:
            for path in group:
                names[path] = (_qualified_parent(path), pair[1])
    return names


def check_unique_samples(csv_names, indexs):
    """Reject rows from different CSVs that would land on the same output file.

    `read_prompt_csv` catches a repeated `index` within one file; across files the composed
    `samples/<folder>/<name>/<index>.mp4` is what has to be unique, since the second write wins silently.
    """
    seen = set()
    for (folder_name, file_name), index in zip(csv_names, indexs):
        key = (folder_name, file_name, index)
        if key in seen:
            raise ValueError(
                f"two --prompt-csv rows would both be written to "
                f"samples/{folder_name}/{file_name}/{index}.mp4, so the second would overwrite the first; "
                "pass each CSV once and keep `index` unique across them"
            )
        seen.add(key)


def _check_header(pmt_path, names, event_cols, has_global=False, has_input_image=False):
    """Check the header names one sample's columns; return the columns every row must carry."""
    line = 1
    missing = [name for name in ("index", "seed") if name not in names]
    if missing:
        _reject(pmt_path, line, f"the header lacks the column(s) {missing}; it has {names}")
    if event_cols and "prompt" in names:
        _reject(
            pmt_path, line,
            f"the header has both `prompt` and {event_cols}: keep one, or it is unclear which text a sample uses",
        )
    if not event_cols and "prompt" not in names:
        _reject(pmt_path, line, f"the header lacks a `prompt` or `event_<N>` column; it has {names}")
    read_cols = ["index", "seed"] + (event_cols if event_cols else ["prompt"])
    if event_cols and has_global:
        read_cols.extend(["global_content_prompt", "global_quality_prompt"])
    if has_input_image:
        read_cols.append("input_image")
    return read_cols


def _check_index(pmt_path, line, index):
    """Check `index` is one safe path component: it becomes the output file name verbatim."""
    if index in _UNSAFE_INDEX:
        _reject(pmt_path, line, f"the `index` cell {index!r} is not a file name")
    if index != index.strip():
        _reject(pmt_path, line, f"the `index` cell {index!r} has leading or trailing whitespace")
    if os.path.basename(index) != index or "/" in index or "\\" in index or os.path.isabs(index):
        _reject(
            pmt_path, line,
            f"the `index` cell {index!r} is a path, not a file name; it would be written outside --output-dir",
        )


def _check_row(pmt_path, line, row, read_cols, event_cols):
    """Check one row carries every column it is read for; return its `index` and parsed seed."""
    if None in row:
        _reject(pmt_path, line, f"the row has more cells than the header has columns: {row[None]}")

    short = [name for name in read_cols if row.get(name) is None]
    if short:
        _reject(pmt_path, line, f"the row ends before the column(s) {short}")

    index = row["index"]
    _check_index(pmt_path, line, index)

    try:
        seed = int(row["seed"])
    except ValueError:
        _reject(pmt_path, line, f"the `seed` cell {row['seed']!r} is not an integer")

    for name in event_cols if event_cols else ["prompt"]:
        if not row[name].strip():
            _reject(pmt_path, line, f"the `{name}` cell is empty")

    return index, seed


def read_prompt_csv(pmt_path):
    """Parse one prompt CSV, rows in file order.

    A malformed header or row raises `ValueError` naming the file and the line, so a batch run fails here,
    before the weights load, rather than on the one dp rank that happens to own the row.
    """
    parent_dir = os.path.basename(os.path.dirname(pmt_path))
    file_name = os.path.splitext(os.path.basename(pmt_path))[0]
    with open(pmt_path, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fnames = reader.fieldnames or []
        _has_global = 'global_content_prompt' in fnames and 'global_quality_prompt' in fnames
        _event_cols = sorted(
            [f for f in fnames if f.startswith('event_') and f[6:].isdigit()],
            key=lambda x: int(x[6:])
        )
        _has_events = len(_event_cols) >= 1
        # Optional image-to-video column; an empty cell means the row has no input image
        _has_input_image = 'input_image' in fnames
        _read_cols = _check_header(pmt_path, fnames, _event_cols, _has_global, _has_input_image)
        _prompts = []
        _seeds = []
        _indexs = []
        _csv_name = []
        _event_prompts = []
        _input_images = []
        _first_line_of_index = {}
        for line in reader:
            _index, _seed = _check_row(pmt_path, reader.line_num, line, _read_cols, _event_cols)
            if _index in _first_line_of_index:
                _reject(
                    pmt_path, reader.line_num,
                    f"the `index` cell {_index!r} already appears on line {_first_line_of_index[_index]}; "
                    "the second sample would overwrite the first",
                )
            _first_line_of_index[_index] = reader.line_num
            _indexs.append(_index)
            _seeds.append(_seed)
            _image = (line['input_image'] or '').strip() if _has_input_image else ''
            _input_images.append(os.path.join(os.path.dirname(pmt_path), _image) if _image else None)
            _csv_name.append((parent_dir, file_name))
            if _has_events:
                g_content = (line.get('global_content_prompt') or '').strip() if _has_global else ''
                g_quality = (line.get('global_quality_prompt') or '').strip() if _has_global else ''
                composed = []
                for ec in _event_cols:
                    e_raw = line[ec].strip()
                    composed.append(' '.join(filter(None, [g_content, e_raw, g_quality])))
                _prompts.append(composed[0])
                _event_prompts.append(composed)
            else:
                _cur_prompt = line['prompt']
                _prompts.append(_cur_prompt)
                _event_prompts.append([_cur_prompt])
    return PromptCsv(
        prompts=_prompts,
        seeds=_seeds,
        indexs=_indexs,
        csv_names=_csv_name,
        event_prompts=_event_prompts,
        input_images=_input_images,
        event_cols=_event_cols,
        has_input_image=_has_input_image,
    )
