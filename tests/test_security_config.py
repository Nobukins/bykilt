import json
import sys
from pathlib import Path

sys.path.append(".")

from src.utils.default_config_settings import (
    default_config,
    load_config_from_file,
    save_config_to_file,
)
from src.utils import utils
from src.utils.utils import (
    fetch_public_https_text,
    resolve_base_url,
    validate_public_https_url,
)


def test_saved_configuration_excludes_api_key_and_uses_json(tmp_path):
    settings = default_config()
    settings["llm_api_key"] = "secret"

    message = save_config_to_file(settings, str(tmp_path))
    path = Path(message.removeprefix("Configuration saved to "))
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert path.suffix == ".json"
    assert "llm_api_key" not in saved


def test_configuration_rejects_wrong_types(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"max_steps": "many"}), encoding="utf-8")

    result = load_config_from_file(path)

    assert result.startswith("Error loading configuration:")


def test_configuration_rejects_disabled_browser_security(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"disable_security": True}), encoding="utf-8")

    result = load_config_from_file(path)

    assert result.startswith("Error loading configuration:")


def test_base_url_cannot_be_overridden_at_request_time(monkeypatch):
    monkeypatch.setenv("OPENAI_ENDPOINT", "https://api.openai.com/v1")

    assert resolve_base_url("openai", "") == "https://api.openai.com/v1"
    try:
        resolve_base_url("openai", "http://169.254.169.254")
    except Exception as error:
        assert "Custom OpenAI endpoints are disabled" in str(error)
    else:
        raise AssertionError("arbitrary base URL was accepted")


def test_llms_url_rejects_insecure_and_private_destinations(monkeypatch):
    monkeypatch.setattr(
        "src.utils.utils.socket.getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 443))],
    )

    try:
        validate_public_https_url("http://example.com/llms.txt")
    except ValueError:
        pass
    else:
        raise AssertionError("HTTP URL was accepted")

    try:
        validate_public_https_url("https://example.com/llms.txt")
    except ValueError:
        pass
    else:
        raise AssertionError("loopback destination was accepted")


def test_llms_request_pins_resolved_address_and_preserves_hostname(monkeypatch):
    created = {}

    class Response:
        status = 200
        headers = {}

        def read(self, _size):
            return b""

        def close(self):
            pass

    class Pool:
        def __init__(self, address, **kwargs):
            created["address"] = address
            created.update(kwargs)

        def urlopen(self, *args, **kwargs):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(
        utils.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("93.184.216.34", 443))],
    )
    monkeypatch.setattr(utils, "HTTPSConnectionPool", Pool)

    assert fetch_public_https_text("https://example.com/llms.txt") == ""
    assert created["address"] == "93.184.216.34"
    assert created["server_hostname"] == "example.com"
    assert created["assert_hostname"] == "example.com"
