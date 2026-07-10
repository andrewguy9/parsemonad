from parsemonad import Store, Position, start_of


def test_store():
    store = Store("hello world")
    assert len(store) == 11
    assert store.slice(0, 5) == "hello"
    assert store.slice(6, 11) == "world"

    list_store = Store([1, 2, 3, 4, 5])
    assert len(list_store) == 5
    assert list_store.slice(1, 3) == [2, 3]


def test_position():
    store = Store("hello world")
    p0 = Position(store, 0)
    assert p0.remaining_len() == 11
    p5 = p0.advance(5)
    assert p5.index == 5
    assert p5.remaining_len() == 6
    assert p5.store is store

    # Equality requires the same Store instance, not just equal contents.
    other_store = Store("hello world")
    p5_other = Position(other_store, 5)
    assert p5 != p5_other
    assert p5 == Position(store, 5)
    assert p5 != p0

    start = start_of("abc")
    assert start.index == 0
    assert start.store.data == "abc"

    try:
        Position(store, -1)
        assert False, "expected ValueError for negative index"
    except ValueError:
        pass
    try:
        Position(store, len(store) + 1)
        assert False, "expected ValueError for out-of-range index"
    except ValueError:
        pass
