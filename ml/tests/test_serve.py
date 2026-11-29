import json
import threading
import urllib.request

from tmbot.model import ModelConfig, PolicyValueNet, save
from tmbot.serve import serve

from test_encode import OBSERVATION, TABLE, card
from test_model import CHOICES


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_serves_choices(tmp_path):
    (tmp_path / "cards.json").write_text(json.dumps([card("Asteroid"), card("Comet", type="event")]))
    model = PolicyValueNet(ModelConfig(n_cards=len(TABLE), card_features=TABLE.features.shape[1], dim=16, hidden=32),
                           TABLE.features)
    save(model, tmp_path / "cards.json", tmp_path / "model")
    server = serve(tmp_path / "model", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/health") as response:
            assert json.loads(response.read()) == {"ok": True}
        decision = {"prompt": "Take your next action", "choices": CHOICES, "observation": OBSERVATION}
        status, body = post(f"{base}/decide", {"decision": decision})
        assert status == 200, body
        assert 0 <= body["choice"] < len(CHOICES)
        status, body = post(f"{base}/decide", {"decision": {"choices": []}})
        assert status == 400
    finally:
        server.shutdown()
