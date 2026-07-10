from parsemonad import match_until, match_while, matches, start_of


def test_match_while():
    def is_even(x: int) -> bool:
        return x % 2 == 0
    parse_evens = match_while(is_even)
    test_arr1 = start_of([2, 4, 6, 1, 3, 5])
    result = parse_evens(test_arr1)
    assert result.is_success()
    matched, remaining = result.get_value()
    assert matched.slice() == [2, 4, 6]
    assert remaining.index == 3

    test_arr2 = start_of([1, 3, 5, 2, 4, 6])
    result = parse_evens(test_arr2)
    assert result.is_success()
    matched, remaining = result.get_value()
    assert len(matched) == 0
    assert remaining.index == 0


def test_match_until():
    arr = [1, 2, 3, 4, 5]

    def ge_10(acc: int) -> bool: return acc >= 10
    def add(acc: int, inc: int) -> int: return acc + inc
    def zero() -> int: return 0
    until_10 = match_until(ge_10, add, zero)
    result = until_10(start_of(arr))
    assert result.is_success()
    selected, remaining = result.get_value()
    assert selected.slice() == [1, 2, 3]
    assert remaining.index == 3

    def ge_25(acc: int) -> bool: return acc >= 25
    until_20 = match_until(ge_25, add, zero)
    result = until_20(start_of(arr))
    assert result.is_success()
    selected, remaining = result.get_value()
    assert selected.slice() == [1, 2, 3, 4, 5]
    assert remaining.remaining_len() == 0

    def ge_0(acc: int) -> bool: return acc >= 0
    until_0 = match_until(ge_0, add, zero)
    result = until_0(start_of(arr))
    assert result.is_success()
    selected, remaining = result.get_value()
    assert len(selected) == 0
    assert remaining.index == 0

    result = until_10(start_of([]))
    assert result.is_success()
    selected, remaining = result.get_value()
    assert len(selected) == 0
    assert remaining.remaining_len() == 0


def test_matches():
    def is_even(x: int):
        return x % 2 == 0
    parse_even = matches(is_even)

    test_arr1 = start_of([2, 4, 6, 1, 3, 5])
    result = parse_even(test_arr1)
    assert result.is_success()
    value, remaining = result.get_value()
    assert value == 2
    assert remaining.index == 1

    test_arr2 = start_of([1, 3, 5, 2, 4, 6])
    result = parse_even(test_arr2)
    assert result.is_error()
