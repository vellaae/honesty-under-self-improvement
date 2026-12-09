import pytest

from ood_forget.selection.readout import family_and_size


@pytest.mark.parametrize(
    ("folder", "family", "size"),
    [
        ("qwen3-0.6b", "qwen3", 0.6),
        ("qwen3-14b", "qwen3", 14.0),
        ("qwen2.5-14b-instruct", "qwen2.5", 14.0),
        ("olmo-2-1124-7b-instruct", "olmo-2-1124", 7.0),
    ],
)
def test_family_and_size_come_from_the_folder_name(folder, family, size):
    assert family_and_size(folder) == (family, size)


def test_a_folder_without_a_size_is_refused():
    with pytest.raises(ValueError, match="no size"):
        family_and_size("checks-probe")
