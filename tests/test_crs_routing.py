"""Exercise the research profile with both transports intercepted before network I/O."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.request import OpenerDirector

from test_services import DECIDE

from mcr import BUILT_IN, Services, WorkRequest, load_profile, resolve


def test_crs_split_and_cloud_request(monkeypatch):
    profile = resolve(load_profile(Path(".experiments/MCR-034/openrouter.toml")), BUILT_IN)
    services = Services.for_profile(
        profile,
        {
            "OPENROUTER_API_KEY": "dummy",
            "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENROUTER_MODEL": "deepseek-v4.1-flash-1214",
            "DECIDE_MODEL": "d3-flash-Artemis",
        },
    )
    seen = []

    def send(self, request, timeout):
        body = json.loads(request.data)
        seen.append(request.full_url)
        if request.host == "openrouter.ai":
            assert request.get_header("Authorization") == "Bearer dummy"
            assert body["reasoning"] == {"enabled": False}
            assert "provider" not in body and "reasoning_effort" not in body
            assert body["model"] == "deepseek-v4.1-flash-1214"
            return io.BytesIO(b'{"choices":[{"message":{"content":"blue"}}]}')
        assert request.get_header("Authorization") is None
        assert body["model"] == "d3-flash-Artemis"
        assert "reasoning" not in body
        return io.BytesIO(b'{"answers":{"q":{"choice":"y","probabilities":{"y":1}}}}')

    monkeypatch.setattr(OpenerDirector, "open", send)
    assert (
        services.ask(SimpleNamespace(id="w", request=WorkRequest("generate", "blue"))).text
        == "blue"
    )
    assert services.ask(SimpleNamespace(id="x", request=DECIDE)).chosen[0].choice == "y"
    assert seen == [
        "https://openrouter.ai/api/v1/chat/completions",
        "http://127.0.0.1:8090/v1/systemone",
    ]
