def check(pages):
    assert pages(0, 10) == []
    assert pages(1, 10) == [1]
    assert pages(20, 10) == [1, 2]
    assert pages(21, 10) == [1, 2, 3]


check(page_numbers)
