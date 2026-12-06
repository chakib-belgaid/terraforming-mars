import pytest

from tmbot.seat import api_url


def test_builds_the_api_url_from_a_player_link():
    assert api_url("http://localhost:8080/player?id=p123abc") == "http://localhost:8080/api/tmbot?id=p123abc"
    assert api_url("http://localhost:8080/player?id=p123abc", difficulty="easy") == \
        "http://localhost:8080/api/tmbot?id=p123abc&difficulty=easy"
    assert api_url("http://localhost:8080/player?id=p123abc", release=True) == \
        "http://localhost:8080/api/tmbot?id=p123abc&release=true"


def test_rejects_links_without_a_player_id_or_invalid_difficulty():
    with pytest.raises(ValueError):
        api_url("http://localhost:8080/game?id=g123")
    with pytest.raises(ValueError):
        api_url("http://localhost:8080/player?id=p123abc", difficulty="impossible")
