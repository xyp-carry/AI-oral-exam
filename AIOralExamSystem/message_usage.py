"""Read model-reported usage; unknown values remain None, never estimated."""

from collections.abc import Mapping


def reported_token_usage(message) -> dict[str, int | None] | None:
    if isinstance(message, Mapping):
        role = message.get("type")
        usage = message.get("usage_metadata") or {}
        metadata = message.get("response_metadata") or {}
    else:
        role = message.type
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = message.response_metadata
    if role != "ai":
        return None
    raw = metadata.get("token_usage") or {}

    def first_count(*values):
        return next((value for value in values if type(value) is int and value >= 0), None)

    input_tokens = first_count(usage.get("input_tokens"), raw.get("prompt_tokens"))
    output_tokens = first_count(usage.get("output_tokens"), raw.get("completion_tokens"))
    total_tokens = first_count(usage.get("total_tokens"), raw.get("total_tokens"))
    cached = first_count(
        (usage.get("input_token_details") or {}).get("cache_read"),
        raw.get("prompt_cache_hit_tokens"),
        (raw.get("prompt_tokens_details") or {}).get("cached_tokens"),
    )
    uncached = first_count(raw.get("prompt_cache_miss_tokens"))
    if input_tokens is None and cached is not None and uncached is not None:
        input_tokens = cached + uncached
    if output_tokens is None and total_tokens is not None and input_tokens is not None:
        output_tokens = first_count(total_tokens - input_tokens)
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    if cached is not None and input_tokens is not None and cached <= input_tokens:
        uncached = input_tokens - cached
    return {
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": total_tokens, "cached_input_tokens": cached,
        "uncached_input_tokens": uncached,
    }
