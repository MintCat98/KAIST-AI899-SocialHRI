from contextlib import contextmanager
from types import SimpleNamespace

import anthropic
import openai
import pytest

from social_hri.models import ModelConnectionError, ModelRequest
from social_hri.providers.astra import AstraModel
from social_hri.providers.fable import FableModel

REQUEST = ModelRequest(system="SYSTEM", text="Instruction: test", image_png=b"\x89PNG-bytes", camera="scene")
CODE = "def policy(robot):\n    return robot.finish()\n"
# Stand-in for the HTTP request the SDK errors carry.
HTTP_REQUEST = SimpleNamespace(headers={}, url="https://example.invalid", method="POST")


class FakeAnthropic:
    def __init__(self, error=None):
        self.calls, self.error = [], error
        self.messages = SimpleNamespace(stream=self._stream)

    @contextmanager
    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=CODE)],
            model="claude-fable-5-2",
            usage=SimpleNamespace(input_tokens=1200, output_tokens=40),
            stop_reason="end_turn",
            stop_details=None,
        )
        yield SimpleNamespace(get_final_message=lambda: message)


class FakeOpenAI:
    def __init__(self, error=None):
        self.calls, self.error = [], error
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            output_text=CODE,
            model="gpt-6-astra",
            usage=SimpleNamespace(input_tokens=1100, output_tokens=35),
            status="completed",
            incomplete_details=None,
        )


def test_fable_request_shape_and_reply():
    client = FakeAnthropic()
    reply = FableModel(client=client).generate(REQUEST)
    (call,) = client.calls
    assert call["model"] == "claude-fable-5-2" and call["system"] == "SYSTEM"
    assert "temperature" not in call and "thinking" not in call and "fallbacks" not in call
    image, text = call["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/png" and text == {"type": "text", "text": REQUEST.text}
    assert reply.text == CODE and reply.model == "claude-fable-5-2"
    assert (reply.input_tokens, reply.output_tokens) == (1200, 40)


def test_astra_request_shape_and_reply():
    client = FakeOpenAI()
    reply = AstraModel(client=client).generate(REQUEST)
    (call,) = client.calls
    assert call["model"] == "gpt-6-astra" and call["instructions"] == "SYSTEM"
    image, text = call["input"][0]["content"]
    assert image["image_url"].startswith("data:image/png;base64,") and text["text"] == REQUEST.text
    assert reply.text == CODE and (reply.input_tokens, reply.output_tokens) == (1100, 35)


def test_both_providers_receive_the_same_image_bytes():
    a, o = FakeAnthropic(), FakeOpenAI()
    FableModel(client=a).generate(REQUEST)
    AstraModel(client=o).generate(REQUEST)
    sent_to_claude = a.calls[0]["messages"][0]["content"][0]["source"]["data"]
    sent_to_openai = o.calls[0]["input"][0]["content"][0]["image_url"].split(",", 1)[1]
    assert sent_to_claude == sent_to_openai


@pytest.mark.parametrize(
    ("model", "error"),
    [
        (FableModel, anthropic.APIConnectionError(request=HTTP_REQUEST)),
        (AstraModel, openai.APIConnectionError(request=HTTP_REQUEST)),
    ],
)
def test_transport_failures_are_not_model_mistakes(model, error):
    client = FakeAnthropic(error) if model is FableModel else FakeOpenAI(error)
    with pytest.raises(ModelConnectionError):
        model(client=client).generate(REQUEST)
