"""Answer judgement agent and runner shared by B/C flows."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional
from uuid import uuid4

from AIOralExamSystem.Agent.base_Agent import BaseAgent
from AIOralExamSystem.Graph.agent_response import parse_agent_json, question_value
from AIOralExamSystem.Prompt.base_prompt import BasePrompt


class CAnswerJudgementAgent(BaseAgent):
    """Run one task with stable rules loaded through BasePrompt."""

    def __init__(self, model_settings: Mapping[str, Any], instructions: str):
        self.prompt_builder = BasePrompt(
            initial_prompt={
                "stable": [{"title": "回答片段判断规则", "content": instructions}],
                "context": [],
                "volatile": [],
            },
            description="回答片段判断规则与本次输入",
        )
        settings = dict(model_settings)
        super().__init__(
            "ExamCAnswerJudgementAgent",
            settings,
            thinking=True,
            response_format=True,
            temperature=float(settings.get("temperature", 0)),
        )

    async def execute(self, task: str):
        return await self.ainvoke_prompt(task)


class CAnswerJudgementRunner:
    """Judge one C-mode answer input."""

    RESULT_KEYS = {
        "fixed_text",
        "corrected_text",
        "answer_type",
        "core_point_focus",
        "matched_core_points",
        "has_fundamental_error",
        "fundamental_error_points",
        "reason",
        "confidence",
        "judgement_route",
        "generation_focus",
    }

    def __init__(
        self,
        answer_judger: Optional[Any] = None,
        model_settings: Optional[Mapping[str, Any]] = None,
    ):
        self.answer_judger = answer_judger
        self.model_settings = dict(model_settings or {})
        self.agent: Optional[CAnswerJudgementAgent] = None
        if self.answer_judger is None and self.model_settings.get("model_name"):
            self.agent = CAnswerJudgementAgent(self.model_settings, self.build_prompts({})[0])

    async def run(
        self,
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        input_text: str,
    ) -> Dict[str, Any]:
        payload = self.build_payload(question, answer, input_text)
        try:
            response = await self._call_agent(payload)
            if isinstance(response, Mapping) and response.get("agent_error"):
                raise RuntimeError(str(response["agent_error"]))
            result = self._normalize_evidence(self._normalize_result(response))
            status, error = "done", ""
        except Exception as exc:
            result = {}
            status, error = "error", str(exc)
        answer_version = payload.get("answer_version")
        output = {
            "type": "c_judgement_result",
            "job_id": (
                f"c_judge_{answer_version:08d}"
                if answer_version is not None else f"c_judge_{uuid4().hex}"
            ),
            "question_id": payload["question_id"],
            "finished": payload["finished"],
            "status": status,
            "error": error,
            "payload": payload,
            "result": result,
        }
        if answer_version is not None:
            output["answer_version"] = answer_version
        return output

    async def _call_agent(self, payload: Dict[str, Any]) -> Any:
        system_prompt, user_prompt = self.build_prompts(payload)
        if self.answer_judger is not None:
            if hasattr(self.answer_judger, "execute"):
                return await self.answer_judger.execute(system_prompt, user_prompt)
            if hasattr(self.answer_judger, "run"):
                return await self.answer_judger.run(payload=payload)
            raise RuntimeError("ANSWER_JUDGER_NOT_CALLABLE")
        if self.agent is None:
            raise RuntimeError("ANSWER_JUDGER_NOT_CONFIGURED")
        return await self.agent.run(task=user_prompt)

    @staticmethod
    def build_payload(
        question: Mapping[str, Any],
        answer: Mapping[str, Any],
        input_text: str,
    ) -> Dict[str, Any]:
        normalized_question = dict(question or {})
        payload = {
            "question_id": str(normalized_question.get("question_id") or ""),
            "question": question_value(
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
            "finished": bool(answer.get("finished")),
        }
        if "version" in answer:
            payload["answer_version"] = int(answer.get("version") or 0)
        return payload

    @staticmethod
    def build_prompts(payload: Mapping[str, Any]) -> tuple[str, str]:
        system_prompt = """
你是口试回答判断 Agent。你只判断用户本次输入文本，不使用历史回答上下文，也不判断是否值得继续深挖。

你只做三件事：
1. 对 input_text 中明显由 STT 识别导致的专业名词、技术术语、英文缩写、框架名、库名、API 名称、算法名、协议名、命令名进行规范化。
2. 判断 input_text 是否明确说出了与当前题目、standard_answer/reference_answer 匹配的正确核心观点。
3. 判断 input_text 是否出现了与当前题目直接相关的完全错误常识、严重事实错误、严重定义错误、严重因果错误或严重技术结论错误。

专业名词规范规则：
- 只修正明显的 STT 或转写错误，例如同音误识别、大小写错误、英文术语转写错误、技术名词误拆分。
- 可以把口语化或误识别的技术词规范为常见写法，例如“瑞艾克特”规范为“React”，“派森”规范为“Python”。
- 不得改写用户的技术结论。
- 不得纠正事实性错误。
- 不得补充新信息。
- 不得扩写答案。
- 不得把模糊表述改成确定表述。
- 必须保留用户原本的肯定、否定、条件、数值和因果关系。

判断规则：
- input_text 是唯一判断对象；不要根据历史上下文、上一轮追问或用户可能想表达的意思补全。
- standard_answer/reference_answer 只作为参考标准，用来识别核心观点和严重错误。
- 只把明确表达出来的内容算作核心观点。
- 泛泛而谈、复述题目、无关铺垫、模糊表态都不算核心观点。
- answer_type 只描述本次 input_text：明确命中核心观点为 core_point_hit；有相关内容但未命中为 core_point_missing；只有“不知道”“记不得”“不会”等无知识内容的表述为 unable_to_answer；离题为 off_topic；无法辨认为 unclear。
- 如果先说“不知道”但随后说出了具体观点，应按实际观点分类，不判为 unable_to_answer。
- 只有明显错误且会误导后续回答的问题，才标记为 has_fundamental_error=true。
- 不要判断“是否可以深挖”。
- 不要生成追问。
- 不要决定最终追问类型或是否结束当前题目；这由考试流程结合完整回答决定。
- judgement_route 只描述本次输入：有严重错误时为 fundamental_error；否则 answer_type 为 core_point_hit 时为 core_point_hit；其他类型为 core_point_missing。
- generation_focus 是本次输入中值得关注的具体观点或错误；缺少核心点时指出参考答案中尚未覆盖的要点，不要生成追问题目。

只返回一个 JSON 对象，不要返回 Markdown、解释或额外文本。
JSON 字段必须包含：
{
  "fixed_text": "规范化后的本次输入文本",
  "answer_type": "core_point_hit|core_point_missing|unable_to_answer|off_topic|unclear",
  "matched_core_points": [],
  "core_point_focus": "",
  "has_fundamental_error": false,
  "fundamental_error_points": [],
  "judgement_route": "fundamental_error|core_point_hit|core_point_missing",
  "generation_focus": "本次输入对应的具体关注点",
  "reason": "简短判断理由",
  "confidence": 0.0
}
        """.strip()
        user_input = {
                "question_id": payload.get("question_id"),
                "question": payload.get("question"),
                "standard_answer": payload.get("standard_answer"),
                "input_text": payload.get("input_text"),
                "finished": payload.get("finished"),
        }
        if "answer_version" in payload:
            user_input["answer_version"] = payload["answer_version"]
        user_prompt = json.dumps(
            user_input,
            ensure_ascii=False,
            indent=2,
        )
        return system_prompt, user_prompt

    @classmethod
    def _normalize_result(cls, response: Any) -> Dict[str, Any]:
        if isinstance(response, Mapping):
            structured = response.get("structured_response")
            if isinstance(structured, Mapping):
                result = dict(structured)
                return cls._with_corrected_alias(result)
            if cls.RESULT_KEYS.intersection(response):
                return cls._with_corrected_alias(dict(response))
            if not any(key in response for key in ("messages", "content", "response")):
                return cls._with_corrected_alias(dict(response))

        result = parse_agent_json(response)
        return cls._with_corrected_alias(result)

    @classmethod
    def _normalize_evidence(cls, result: Dict[str, Any]) -> Dict[str, Any]:
        answer_type = str(result.get("answer_type") or "").strip().lower()
        if answer_type not in {
            "core_point_hit", "core_point_missing", "unable_to_answer", "off_topic", "unclear",
        }:
            raise ValueError("ANSWER_JUDGEMENT_INVALID_RESULT: answer_type")
        result["answer_type"] = answer_type

        for key in ("has_fundamental_error",):
            if key not in result:
                raise ValueError(f"ANSWER_JUDGEMENT_INVALID_RESULT: {key}")
            value = result[key]
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and value in (0, 1):
                result[key] = bool(value)
                continue
            if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
                result[key] = value.strip().lower() in {"true", "1"}
                continue
            raise ValueError(f"ANSWER_JUDGEMENT_INVALID_RESULT: {key}")

        for key in ("matched_core_points", "fundamental_error_points"):
            value = result.get(key)
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"ANSWER_JUDGEMENT_INVALID_RESULT: {key}")
            result[key] = [item.strip() for item in value if item.strip()]

        focus = result.get("core_point_focus")
        if focus is not None and not isinstance(focus, str):
            raise ValueError("ANSWER_JUDGEMENT_INVALID_RESULT: core_point_focus")
        result["core_point_focus"] = (focus or "").strip()

        expected_route = (
            "fundamental_error" if result["has_fundamental_error"]
            else "core_point_hit" if answer_type == "core_point_hit"
            else "core_point_missing"
        )
        if result.get("judgement_route") != expected_route:
            raise ValueError("ANSWER_JUDGEMENT_INVALID_RESULT: judgement_route")
        generation_focus = result.get("generation_focus")
        if not isinstance(generation_focus, str) or not generation_focus.strip():
            raise ValueError("ANSWER_JUDGEMENT_INVALID_RESULT: generation_focus")
        result["generation_focus"] = generation_focus.strip()
        return result

    @staticmethod
    def _with_corrected_alias(result: Dict[str, Any]) -> Dict[str, Any]:
        fixed_text = str(
            result.get("fixed_text")
            or result.get("corrected_text")
            or result.get("fixed_accumulated_answer")
            or result.get("corrected_answer")
            or ""
        ).strip()
        if fixed_text:
            result["fixed_text"] = fixed_text
            result["corrected_text"] = fixed_text
        return result
