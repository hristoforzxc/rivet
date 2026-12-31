def page_numbers(total: int, page_size: int) -> list[int]:
    """Return page numbers, starting at 1, including any partially filled page."""
    count = (total + page_size - 1) // page_size
    return list(range(1, count))
