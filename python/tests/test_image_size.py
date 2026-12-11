"""What the size check says of an image, by its role and the memory of the machine."""

from __future__ import annotations

from belljar.io.image_size import GB, check_image_size


def test_three_sizes_are_ok_or_large_with_a_reason_and_none_is_refused() -> None:
    small = check_image_size(1215, 1266, 1, 1, 8, "alignment", memory_bytes=16 * GB)
    cells = check_image_size(12145, 12661, 1, 1, 8, "detection", memory_bytes=16 * GB)
    huge = check_image_size(24290, 25322, 1, 10, 16, "detection", memory_bytes=16 * GB)

    assert small == {"level": "ok", "reason": None}
    assert cells == {"level": "ok", "reason": None}
    assert huge == {
        "level": "large",
        "reason": "Needs about 36 GB of memory, and this machine has 16 GB. Takes about "
        "22 minutes to sharpen.",
    }
    assert check_image_size(2500, 2607, 1, 1, 8, "alignment", memory_bytes=16 * GB) == {
        "level": "large",
        "reason": "Alignment takes several minutes per section at this size.",
    }
    # The same image of cells is large where the machine has less memory.
    assert check_image_size(12145, 12661, 1, 1, 8, "detection", memory_bytes=8 * GB) == {
        "level": "large",
        "reason": "Needs about 8 GB of memory, and this machine has 8 GB.",
    }
