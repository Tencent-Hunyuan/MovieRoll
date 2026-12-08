"""Unit tests for `movieroll.utils.prompt_csv` argument validation.

The prompt CSV decides both what is generated and where it lands, and a malformed row used to survive the
"fail before the weights load" check: a missing `prompt` cell became `None` and only failed later, on the one
dp rank that owned the row. These tests pin the header/row checks that now reject it at parse time, with the
file and line in the message.

Standard library only: no torch, no CUDA, no checkpoints.
"""

import os

import pytest

from movieroll.utils.prompt_csv import read_prompt_csv


def _csv(tmp_path, text, name="prompts.csv"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


# ----------------------------------------------------------------------------------------------
# valid files keep parsing as before
# ----------------------------------------------------------------------------------------------

def test_prompt_column_csv(tmp_path):
    parsed = read_prompt_csv(_csv(tmp_path, "index,seed,prompt\n0,930,a cat\n1,931,a dog\n"))
    assert parsed.prompts == ["a cat", "a dog"]
    assert parsed.seeds == [930, 931]
    assert parsed.indexs == ["0", "1"]
    assert parsed.event_prompts == [["a cat"], ["a dog"]]
    assert parsed.event_cols == []


def test_event_columns_sort_numerically(tmp_path):
    parsed = read_prompt_csv(_csv(tmp_path, "index,seed,event_1,event_2,event_10\n0,7,a,b,j\n"))
    assert parsed.event_cols == ["event_1", "event_2", "event_10"]
    assert parsed.event_prompts == [["a", "b", "j"]]
    assert parsed.prompts == ["a"]


def test_global_prompts_join_when_both_columns_exist(tmp_path):
    text = "index,seed,event_1,global_content_prompt,global_quality_prompt\n0,1,e1,C,Q\n"
    assert read_prompt_csv(_csv(tmp_path, text)).event_prompts == [["C e1 Q"]]


def test_global_prompts_ignored_when_only_one_column_exists(tmp_path):
    text = "index,seed,event_1,global_content_prompt\n0,1,e1,C\n"
    assert read_prompt_csv(_csv(tmp_path, text)).event_prompts == [["e1"]]


def test_input_image_resolves_against_the_csv_directory(tmp_path):
    text = "index,seed,prompt,input_image\n0,1,a,\n1,2,b,f.png\n"
    parsed = read_prompt_csv(_csv(tmp_path, text))
    assert parsed.has_input_image is True
    assert parsed.input_images[0] is None
    assert parsed.input_images[1] == os.path.join(str(tmp_path), "f.png")


# ----------------------------------------------------------------------------------------------
# short rows: the bug this change fixes
# ----------------------------------------------------------------------------------------------

def test_short_prompt_row_is_rejected_with_file_and_line(tmp_path):
    path = _csv(tmp_path, 'index,seed,prompt\n0,930,"a cat"\n1,931\n')
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    message = str(excinfo.value)
    assert message.startswith(path)
    assert ":3:" in message
    assert "prompt" in message


def test_short_event_row_is_rejected_with_file_and_line(tmp_path):
    path = _csv(tmp_path, "index,seed,event_1,event_2\n0,930,first,second\n1,931,only_first\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    message = str(excinfo.value)
    assert ":3:" in message
    assert "event_2" in message


def test_row_with_more_cells_than_the_header_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt\n0,930,a,b\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "more cells" in str(excinfo.value)


def test_empty_prompt_cell_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt\n0,930,   \n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "empty" in str(excinfo.value)


def test_non_integer_seed_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt\n0,notanint,a\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "seed" in str(excinfo.value) and ":2:" in str(excinfo.value)


# ----------------------------------------------------------------------------------------------
# header
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("header", ["seed,prompt", "index,prompt", "index,seed"])
def test_header_must_carry_index_seed_and_a_prompt_source(tmp_path, header):
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(_csv(tmp_path, f"{header}\n1,2\n"))
    assert "header" in str(excinfo.value)


def test_header_with_prompt_and_events_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt,event_1\n0,1,a,b\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "both" in str(excinfo.value)


# ----------------------------------------------------------------------------------------------
# index: it becomes the output file name
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("index", ["../../escape", "/tmp/absolute", "a/b", "a\\b", "..", ".", ""])
def test_unsafe_index_is_rejected(tmp_path, index):
    path = _csv(tmp_path, f"index,seed,prompt\n{index},1,a\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "index" in str(excinfo.value)


def test_index_with_surrounding_whitespace_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt\n 7 ,1,a\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    assert "whitespace" in str(excinfo.value)


def test_duplicate_index_is_rejected(tmp_path):
    path = _csv(tmp_path, "index,seed,prompt\n7,1,a\n7,2,b\n")
    with pytest.raises(ValueError) as excinfo:
        read_prompt_csv(path)
    message = str(excinfo.value)
    assert ":3:" in message and "line 2" in message


def test_index_may_be_any_safe_file_name(tmp_path):
    parsed = read_prompt_csv(_csv(tmp_path, "index,seed,prompt\nclip_01-final,1,a\n"))
    assert parsed.indexs == ["clip_01-final"]
