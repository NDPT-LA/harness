"""A scripted stand-in for `anthropic.Anthropic().beta.messages`.

Supports both `create(**kw)` and `stream(**kw)` (as a context manager that
yields text deltas and returns the scripted message from get_final_message()).
"""

from types import SimpleNamespace as NS


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def resp(stop_reason, *content, input_tokens=10, output_tokens=5):
    return NS(stop_reason=stop_reason, content=list(content),
              usage=NS(input_tokens=input_tokens, output_tokens=output_tokens,
                       cache_read_input_tokens=0, cache_creation_input_tokens=0))


class _FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        if isinstance(self.message, Exception):
            raise self.message
        for block in self.message.content:
            if block.type == "text":
                yield NS(type="content_block_delta", delta=NS(type="text_delta", text=block.text))

    def get_final_message(self):
        return self.message


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def _next(self, kwargs):
        # Snapshot messages: the agent keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)

    def create(self, **kwargs):
        return self._next(kwargs)

    def stream(self, **kwargs):
        return _FakeStream(self._next(kwargs))


def claude(client, clearance=None, **cfg):
    """An AnthropicProvider over a fake client (cleared for everything by default)."""
    from harness.providers.anthropic import AnthropicConfig, AnthropicProvider
    from harness.sensitivity import Level

    return AnthropicProvider(client, AnthropicConfig(**cfg), clearance=clearance or Level.RESTRICTED)
