"""Shared model response parsing for B/C exam flows."""

import json
import re
from typing import Any, Dict


def question_value(
    question: Dict[str, Any],
    keys: tuple[str, ...],
) -> str:
    for key in keys:
        value = question.get(key)
        if value:
            return str(value).strip()
    return ""


def parse_agent_json(response: Any) -> Dict[str, Any]:
    if isinstance(response, dict):
        judgement_keys = {
            "answer_correct",
            "correctness_level",
            "has_problem",
            "problem",
            "needs_followup",
            "mistakes",
            "errors",
            "issues",
        }
        if judgement_keys.intersection(response):
            return dict(response)
        structured = response.get("structured_response")
        if isinstance(structured, dict):
            return dict(structured)

    text = str(response_content(response) or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|JSON)?\s*\n?", "", text, count=1)
        text = re.sub(r"\n?```\s*$", "", text, count=1)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match is None:
            raise ValueError("No JSON object found in model response")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("MODEL_RESPONSE_MUST_BE_OBJECT")
    return parsed


def response_content(response: Any) -> str:
    if isinstance(response, dict):
        messages = response.get("messages")
        if isinstance(messages, list):
            for message in reversed(messages):
                content = response_content(message)
                if content:
                    return content
        content = response.get("content")
        if isinstance(content, list):
            return "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )
        if content is not None:
            return str(content)
        if isinstance(response.get("response"), dict):
            return response_content(response["response"])
    content = getattr(response, "content", None)
    if content is not None:
        if isinstance(content, list):
            return "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )
        return str(content)
    return str(response or "")
