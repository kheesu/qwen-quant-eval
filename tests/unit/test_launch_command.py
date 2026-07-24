"""render_launch_command fills managed-launch placeholders per condition —
this is what makes an autonomous weight/kv/mtp sweep load its own model."""

from qeval.engines import render_launch_command

_ARGS = [
    "llama-server",
    "--model",
    "{model_path}",
    "--host",
    "{host}",
    "--port",
    "{port}",
    "--ctx-size",
    "{ctx_size}",
    "--parallel",
    "{n_parallel}",
]


def test_fills_all_tokens_from_resolved_condition() -> None:
    cmd = render_launch_command(
        _ARGS,
        model_path="models/qwen36-27b-gguf-q4-k-m/w.gguf",
        context_length=32768,
        concurrency=4,
        endpoint="http://127.0.0.1:8081",
    )
    assert cmd[cmd.index("--model") + 1] == "models/qwen36-27b-gguf-q4-k-m/w.gguf"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8081"
    # --ctx-size is the TOTAL budget = context_length * concurrency, so each of
    # the 4 slots gets the full 32768-token context (llama.cpp divides n_ctx).
    assert cmd[cmd.index("--ctx-size") + 1] == str(32768 * 4)
    assert cmd[cmd.index("--parallel") + 1] == "4"


def test_ctx_size_equals_context_length_at_concurrency_one() -> None:
    cmd = render_launch_command(
        _ARGS, model_path="x", context_length=4096, concurrency=1,
        endpoint="http://127.0.0.1:8080",
    )
    assert cmd[cmd.index("--ctx-size") + 1] == "4096"
    assert cmd[cmd.index("--parallel") + 1] == "1"


def test_two_conditions_differ_only_in_model() -> None:
    a = render_launch_command(_ARGS, model_path="models/a.gguf", context_length=4096,
                              concurrency=1, endpoint="http://127.0.0.1:8080")
    b = render_launch_command(_ARGS, model_path="models/b.gguf", context_length=4096,
                              concurrency=1, endpoint="http://127.0.0.1:8080")
    assert a != b
    assert a[a.index("--model") + 1] == "models/a.gguf"
    assert b[b.index("--model") + 1] == "models/b.gguf"


def test_args_without_placeholders_pass_through() -> None:
    cmd = render_launch_command(["llama-server", "--flash-attn"], model_path="x",
                                context_length=1, concurrency=1, endpoint="http://h:1")
    assert cmd == ["llama-server", "--flash-attn"]
