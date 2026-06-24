"""Tests for the markdown table helper."""

from camera_trap_id.markdown import markdown_table


def test_markdown_table_builds_header_separator_and_rows():
    lines = markdown_table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert lines == [
        "| a | b |",
        "| --- | --- |",
        "| 1 | 2 |",
        "| 3 | 4 |",
    ]


def test_markdown_table_separator_matches_column_count():
    # The separator always has one --- per header, so it cannot drift from the columns.
    assert markdown_table(["x", "y", "z"], [])[1] == "| --- | --- | --- |"


def test_markdown_table_with_no_rows_is_header_and_separator_only():
    assert markdown_table(["only"], []) == ["| only |", "| --- |"]
