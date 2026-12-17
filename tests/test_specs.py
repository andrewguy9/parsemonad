import pytest

from parsemonad import ParseError, is_a, keys


def test_is_a_success():
    spec = is_a(int)
    assert spec(36) == 36


def test_is_a_failure():
    spec = is_a(int)
    with pytest.raises(ParseError):
        spec("thirty-six")


def test_keys_required_fields():
    UserRecord = keys("UserRecord", req={"name": is_a(str), "age": is_a(int)})
    assert UserRecord({"name": "Ada", "age": 36}) == {"name": "Ada", "age": 36}


def test_keys_order_independent():
    UserRecord = keys("UserRecord", req={"name": is_a(str), "age": is_a(int)})
    assert UserRecord({"age": 36, "name": "Ada"}) == {"name": "Ada", "age": 36}


def test_keys_missing_required():
    UserRecord = keys("UserRecord", req={"name": is_a(str), "age": is_a(int)})
    with pytest.raises(ParseError) as exc_info:
        UserRecord({"name": "Ada"})
    assert "missing required key 'age'" in exc_info.value.error


def test_keys_bad_value_chains_cause():
    UserRecord = keys("UserRecord", req={"name": is_a(str), "age": is_a(int)})
    with pytest.raises(ParseError) as exc_info:
        UserRecord({"name": "Ada", "age": "thirty-six"})
    err = exc_info.value
    assert "bad value for 'age'" in err.error
    assert err.cause is not None
    assert "expected int" in err.cause.error


def test_keys_optional_present():
    UserRecord = keys("UserRecord",
                       req={"name": is_a(str)},
                       opt={"email": is_a(str)})
    assert UserRecord({"name": "Ada", "email": "ada@example.com"}) == {
        "name": "Ada", "email": "ada@example.com",
    }


def test_keys_optional_absent():
    UserRecord = keys("UserRecord",
                       req={"name": is_a(str)},
                       opt={"email": is_a(str)})
    assert UserRecord({"name": "Ada"}) == {"name": "Ada"}


def test_keys_optional_bad_value():
    UserRecord = keys("UserRecord",
                       req={"name": is_a(str)},
                       opt={"email": is_a(str)})
    with pytest.raises(ParseError) as exc_info:
        UserRecord({"name": "Ada", "email": 12345})
    assert "bad value for 'email'" in exc_info.value.error


def test_keys_non_dict_input():
    UserRecord = keys("UserRecord", req={"name": is_a(str)})
    with pytest.raises(ParseError) as exc_info:
        UserRecord(["not", "a", "dict"])
    assert "expected a dict" in exc_info.value.error
