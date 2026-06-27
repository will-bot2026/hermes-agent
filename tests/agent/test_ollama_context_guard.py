from types import SimpleNamespace

from agent.conversation_loop import _ollama_context_limit_error


def _agent(runtime_ctx: int, tool_count: int = 1):
    return SimpleNamespace(
        tools=[{"name": f"tool_{i}"} for i in range(tool_count)],
        _ollama_num_ctx=runtime_ctx,
        model="ornith-test",
        base_url="http://127.0.0.1:11434/v1",
        provider="custom",
        session_id="test-session",
    )


def test_allows_small_ollama_context_when_request_fits():
    # 4k request + 2k reserve fits comfortably in an 8k local context.
    assert _ollama_context_limit_error(_agent(8192), 4000) is None


def test_blocks_small_ollama_context_when_request_would_not_fit():
    msg = _ollama_context_limit_error(_agent(8192), 7000)
    assert msg is not None
    assert "needs about" in msg
    assert "request +" in msg


def test_skips_guard_without_tools():
    agent = _agent(2048, tool_count=0)
    agent.tools = []
    assert _ollama_context_limit_error(agent, 100_000) is None


def test_large_ollama_context_still_blocks_if_current_request_exceeds_it():
    msg = _ollama_context_limit_error(_agent(65536), 70_000)
    assert msg is not None
    assert "ornith-test" in msg
