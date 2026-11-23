"""Follow-up question agent and runner for C mode."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

from AIOralExamSystem.Agent.base_Agent import BaseAgent
from AIOralExamSystem.Graph.agent_response import parse_agent_json, question_value
from AIOralExamSystem.Prompt.base_prompt import BasePrompt


class CFollowupQuestionAgent(BaseAgent):
    """Run one task with stable rules loaded through BasePrompt."""

    def __init__(self, model_settings: Mapping[str, Any], instructions: str):
        self.prompt_builder = BasePrompt(
            initial_prompt={
                "stable": [{"title": "追问题目生成规则", "content": instructions}],
                "context": [],
                "volatile": [],
            },
            description="追问题目生成规则与当前题目、回答判断",
        )
        settings = dict(model_settings)
        super().__init__(
            "ExamCFollowupQuestionAgent",
            settings,
            thinking=True,
            response_format=True,
            temperature=float(settings.get("temperature", 0)),
        )

    async def execute(self, task: str):
        return await self.ainvoke_prompt(task)


class CFollowupQuestionRunner:
    """Generate a follow-up question for one C-mode judgement result."""

    def __init__(
        self,
        question_generator: Optional[Any] = None,
        model_settings: Optional[Mapping[str, Any]] = None,
    ):
        self.question_generator = question_generator
        self.model_settings = dict(model_settings or {})
        self.agent: Optional[CFollowupQuestionAgent] = None
        if self.question_generator is None and self.model_settings.get("model_name"):
            self.agent = CFollowupQuestionAgent(self.model_settings, self.build_prompts({})[0])

    @property
    def configured(self) -> bool:
        return self.question_generator is not None or self.agent is not None

    async def run(
        self,
        generation_id: str,
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        judgement: Mapping[str, Any],
        input_text: str,
    ) -> Dict[str, Any]:
        payload = self.build_payload(question, answer, judgement, input_text)
        try:
            response = await self._call_agent(payload)
            if isinstance(response, Mapping) and response.get("agent_error"):
                raise RuntimeError(str(response["agent_error"]))
            result = self._normalize_result(response)
            generated_question = self._normalize_question(result)
            if payload["followup_kind"] == "keyword_hint":
                keyword = str(result.get("hint_keyword") or "").strip()
                if not keyword or len(keyword) > 30 or "\n" in keyword:
                    raise ValueError("FOLLOWUP_HINT_KEYWORD_INVALID")
                content = str(generated_question["question_content"])
                if any(phrase in content for phrase in (
                    "你提到", "你刚才说", "你刚刚说", "你之前说", "你认为",
                )):
                    raise ValueError("FOLLOWUP_HINT_UNGROUNDED_ATTRIBUTION")
                prefix = f"请从「{keyword}」角度回答："
                if not content.startswith(prefix):
                    content = f"{prefix}{content}"
                generated_question["question_content"] = content
                generated_question["content"] = content
                generated_question["hint_keyword"] = keyword
            status, error = "done", ""
        except Exception as exc:
            result = {}
            generated_question = None
            status, error = "error", str(exc)
        return {
            "type": "c_followup_question_result",
            "generation_id": generation_id,
            "source_question_id": payload["source_question_id"],
            "question_reason": str((generated_question or {}).get("question_reason") or ""),
            "status": status,
            "error": error,
            "payload": payload,
            "question": generated_question,
            "result": result,
        }

    async def _call_agent(self, payload: Dict[str, Any]) -> Any:
        system_prompt, user_prompt = self.build_prompts(payload)
        if self.question_generator is not None:
            if hasattr(self.question_generator, "execute"):
                return await self.question_generator.execute(system_prompt, user_prompt)
            if hasattr(self.question_generator, "run"):
                return await self.question_generator.run(payload=payload)
            raise RuntimeError("QUESTION_GENERATOR_NOT_CALLABLE")
        if self.agent is None:
            raise RuntimeError("QUESTION_GENERATOR_NOT_CONFIGURED")
        return await self.agent.run(task=user_prompt)

    @staticmethod
    def build_payload(
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        judgement: Mapping[str, Any],
        input_text: str,
    ) -> Dict[str, Any]:
        normalized_question = dict(question or {})
        result = dict(judgement.get("result") or {})
        matched_core_points = CFollowupQuestionRunner._text_list(
            result.get("matched_core_points")
        )
        fundamental_error_points = CFollowupQuestionRunner._text_list(
            result.get("fundamental_error_points")
        )
        generation_focus = CFollowupQuestionRunner._first_text(
            result.get("generation_focus"),
            result.get("core_point_focus"),
            matched_core_points,
            fundamental_error_points,
            default="标准答案核心要点",
        )
        return {
            "source_question_id": str(normalized_question.get("question_id") or ""),
            "parent_question": question_value(
                normalized_question,
                ("question_content", "content", "question", "text"),
            ),
            "standard_answer": question_value(
                normalized_question,
                (
                    "standard_answer",
                    "reference_answer",
                    "answer_key",
                    "correct_answer",
                ),
            ),
            "input_text": str(input_text or ""),
            "fixed_text": str(
                result.get("fixed_text")
                or result.get("corrected_text")
                or input_text
                or ""
            ),
            "followup_kind": str(result.get("followup_kind") or ""),
            "generation_focus": generation_focus,
            "judgement_route": str(result.get("judgement_route") or ""),
            "core_point_focus": str(result.get("core_point_focus") or ""),
            "matched_core_points": matched_core_points,
            "fundamental_error_points": fundamental_error_points,
            "judgement": result,
        }

    @staticmethod
    def build_prompts(payload: Mapping[str, Any]) -> tuple[str, str]:
        system_prompt = """
你是口试追问题目生成 Agent。你会收到当前父题、参考答案、用户本次输入、专业名词规范化后的文本、候选追问类型，以及回答判断结果。

任务：生成一道可以接在当前父题之后的口试追问题。

规则：
- followup_kind=missing_core 时，生成问题A：围绕 standard_answer/reference_answer 的关键核心点提问，用于面试者没有明确说出正确核心观点的情况，不要直接泄露答案。
- followup_kind=keyword_deepen 时，生成问题B：围绕 matched_core_points、core_point_focus 或 generation_focus 中已经命中的正确核心观点继续追问。
- followup_kind=serious_error 时，生成问题C：围绕 fundamental_error_points 或 generation_focus 中的严重错误点提问，目标是确认用户为什么产生该错误理解。
- followup_kind=keyword_hint 时，为只表示“不会/记不得”的考生生成提示性追问。从参考答案中选一个简短的关键术语或概念作为 hint_keyword；参考答案为空时从父题中选一个。不要给出结论、完整答案或多个关键词。question_content 只写一道直接的问题，不要重复关键词提示；系统会自动在前面加“请从「hint_keyword」角度回答：”。不要说“你提到”“你刚才说”或暗示考生已给出观点。
- 只生成一道题，不要生成多个备选。
- 题目必须适合口试现场直接问出。
- 不要在题目中泄露完整标准答案；keyword_hint 允许给出一个关键词。
- standard_answer 写 1–3 个编号要点，最多 3 个；简单问题不必凑满 3 个。每点独占一行，只写与追问直接相关的核心事实或步骤，相关内容合并表达。

只返回一个 JSON 对象，不要返回 Markdown、解释或额外文本。
JSON 字段必须包含：
{
  "question_content": "追问题目",
  "hint_keyword": "keyword_hint 类型必填的单个关键词，其他类型可为空字符串",
  "standard_answer": "1. 核心要点一\\n2. 核心要点二",
  "reason": "为什么生成这道追问"
}
        """.strip()
        user_prompt = json.dumps(
            {
                "parent_question": payload.get("parent_question"),
                "standard_answer": payload.get("standard_answer"),
                "input_text": payload.get("input_text"),
                "fixed_text": payload.get("fixed_text"),
                "followup_kind": payload.get("followup_kind"),
                "generation_focus": payload.get("generation_focus"),
                "judgement_route": payload.get("judgement_route"),
                "core_point_focus": payload.get("core_point_focus"),
                "matched_core_points": payload.get("matched_core_points"),
                "fundamental_error_points": payload.get("fundamental_error_points"),
                "judgement": payload.get("judgement"),
            },
            ensure_ascii=False,
            indent=2,
        )
        return system_prompt, user_prompt

    @staticmethod
    def _text_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value or "").strip()
        return [text] if text else []

    @staticmethod
    def _first_text(*values: Any, default: str = "") -> str:
        for value in values:
            if isinstance(value, list):
                for item in value:
                    text = str(item or "").strip()
                    if text:
                        return text
                continue
            text = str(value or "").strip()
            if text:
                return text
        return default

    @staticmethod
    def _normalize_result(response: Any) -> Dict[str, Any]:
        if isinstance(response, Mapping):
            structured = response.get("structured_response")
            if isinstance(structured, Mapping):
                return dict(structured)
            if not any(key in response for key in ("messages", "content", "response")):
                return dict(response)
        return parse_agent_json(response)

    @staticmethod
    def _normalize_question(result: Mapping[str, Any]) -> Dict[str, Any]:
        source = dict(result or {})
        nested_question = source.get("question")
        if isinstance(nested_question, Mapping):
            source.update(dict(nested_question))
        content = question_value(
            source,
            ("question_content", "content", "question", "text"),
        )
        if not content:
            raise ValueError("FOLLOWUP_QUESTION_CONTENT_REQUIRED")
        standard_answer = question_value(
            source,
            ("standard_answer", "reference_answer", "answer_key", "correct_answer"),
        )
        question = dict(source)
        question["question_content"] = content
        question["content"] = content
        question["question_reason"] = str(source.get("reason") or source.get("question_reason") or "")
        question.pop("relation", None)
        if standard_answer:
            question["standard_answer"] = standard_answer
        return question
