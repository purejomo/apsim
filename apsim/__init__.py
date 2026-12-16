# apsim: V80 어텐션 풀을 흉내내는 vLLM 어텐션 백엔드 플러그인 (설계: docs/design.md)


def vllm_plugin():
    """vLLM general plugin (entry point apsim:vllm_plugin).
    `--attention-backend CUSTOM` 으로 apsim 백엔드를 고른다. 고르지 않으면 vLLM은 그대로 동작한다."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    register_backend(AttentionBackendEnum.CUSTOM, "apsim.backend.APoolBackend")
