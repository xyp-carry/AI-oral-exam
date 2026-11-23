"""Single-question evaluation agent shared by B/C exam flows."""

from __future__ import annotations

import json
from typing import Any, Mapping

from AIOralExamSystem.Agent.base_Agent import BaseAgent
from AIOralExamSystem.Graph.agent_response import parse_agent_json, question_value
from AIOralExamSystem.Prompt.base_prompt import BasePrompt


QUESTION_EVALUATION_RULES = """
你是口试单题评价 Agent。你只依据输入的 question、standard_answer 和 student_answer 判断学生是否回答正确。

规则：
- student_answer 是学生对当前题的完整回答。
- standard_answer/reference_answer 是判断依据；如果标准答案为空，则根据题目和常识谨慎评价。
- 不要因为学生没有逐字复述标准答案就判错，重点看核心含义是否覆盖。
- 不要编造学生没有表达的内容。
- 不生成追问，不重新设计题目。
- answer_type 根据完整 student_answer 判断：只有“不知道”“记不得”“不会”等无知识内容的表述时为 unable_to_answer；明确命中核心点为 core_point_hit；有相关内容但未命中为 core_point_missing；离题为 off_topic；无法辨认为 unclear。即使开头说了“不知道”，只要后面给出具体观点，就不能判为 unable_to_answer。
- answer_type 为 unable_to_answer 时，correctness 必须是 missing。

只返回一个 JSON 对象，不要返回 Markdown、解释或额外文本。
JSON 字段必须包含：
{
  "is_correct": false,
  "answer_type": "core_point_hit|core_point_missing|unable_to_answer|off_topic|unclear",
  "correctness": "correct|partially_correct|incorrect|missing|unclear",
  "coverage": "充分|部分|不足|无法判断",
  "summary": "对本题回答质量的简短总结",
  "missing_points": [],
  "wrong_points": [],
  "reason": "判断理由",
  "confidence": 0.0
}

判定类别：正确=核心结论正确且覆盖充分；部分正确=有正确要点但覆盖不全且没有关键错误；
错误=有明显错误结论；未命中=空白、离题或没有有效要点；无法辨认时用 unclear。
""".strip()


def build_question_evaluation_prompt() -> BasePrompt:
    return BasePrompt(
        initial_prompt={
            "stable": [{"title": "单题评价规则", "content": QUESTION_EVALUATION_RULES}],
            "context": [],
            "volatile": [],
        },
        description="口试单题评价规则与当前题目、标准答案、完整回答",
    )


class CQuestionEvaluationAgent(BaseAgent):
    """Evaluate one completed answer using the layered prompt builder."""

    def __init__(self, model_settings: Mapping[str, Any]):
        self.prompt_builder = build_question_evaluation_prompt()
        settings = dict(model_settings)
        super().__init__(
            "ExamCQuestionEvaluationAgent",
            settings,
            thinking=True,
            response_format=True,
            temperature=float(settings.get("temperature", 0)),
        )

    async def execute(self, payload: Mapping[str, Any]):
        return await self.ainvoke_prompt(self.build_task(payload))

    @staticmethod
    def build_task(payload: Mapping[str, Any]) -> str:
        task = {
            "question_id": payload.get("question_id"),
            "question": payload.get("question"),
            "standard_answer": payload.get("standard_answer"),
            "student_answer": payload.get("student_answer"),
            "finished": payload.get("finished"),
        }
        if "answer_version" in payload:
            task["answer_version"] = payload["answer_version"]
        return json.dumps(
            task,
            ensure_ascii=False,
            indent=2,
        )


class CQuestionEvaluationRunner:
    """Evaluate a completed B/C-mode answer against the question standard."""

    RESULT_KEYS = {
        "is_correct", "correctness", "answer_type", "coverage", "summary",
        "missing_points", "wrong_points", "reason", "confidence",
    }

    def __init__(self, question_evaluator=None, model_settings=None):
        self.question_evaluator = question_evaluator
        self.model_settings = dict(model_settings or {})
        self.agent = None
        if self.question_evaluator is None and self.model_settings.get("model_name"):
            self.agent = CQuestionEvaluationAgent(self.model_settings)

    @property
    def configured(self):
        return self.question_evaluator is not None or self.agent is not None

    async def run(self, question, answer):
        payload = self.build_payload(question, answer)
        try:
            response = await self._call_agent(payload)
            if isinstance(response, Mapping) and response.get("agent_error"):
                raise RuntimeError(str(response["agent_error"]))
            result = self._normalize_result(response)
            self._validate_answer_type(result)
            status, error = "done", ""
        except Exception as exc:
            result = {}
            status, error = "error", str(exc)
        output = {
            "type": "c_question_evaluation_result",
            "question_id": payload["question_id"],
            "status": status,
            "error": error,
            "payload": payload,
            "result": result,
        }
        if "answer_version" in payload:
            output["answer_version"] = payload["answer_version"]
        return output

    async def _call_agent(self, payload):
        if self.question_evaluator is not None:
            if hasattr(self.question_evaluator, "execute"):
                system_prompt, user_prompt = self.build_prompts(payload)
                return await self.question_evaluator.execute(system_prompt, user_prompt)
            if hasattr(self.question_evaluator, "run"):
                return await self.question_evaluator.run(payload=payload)
            raise RuntimeError("QUESTION_EVALUATOR_NOT_CALLABLE")
        if self.agent is None:
            raise RuntimeError("QUESTION_EVALUATOR_NOT_CONFIGURED")
        return await self.agent.run(payload=payload)

    @staticmethod
    def build_prompts(payload):
        return (
            build_question_evaluation_prompt().build_system_prompt(),
            CQuestionEvaluationAgent.build_task(payload),
        )

    @staticmethod
    def build_payload(question, answer):
        normalized_question = dict(question or {})
        payload = {
            "question_id": str(normalized_question.get("question_id") or ""),
            "question": question_value(normalized_question, ("question_content", "content", "question", "text")),
            "standard_answer": question_value(normalized_question, ("standard_answer", "reference_answer", "answer_key", "correct_answer")),
            "student_answer": str(answer.get("corrected_text") or answer.get("text") or ""),
            "finished": bool(answer.get("finished")),
        }
        if "version" in answer:
            payload["answer_version"] = int(answer.get("version") or 0)
        return payload

    @classmethod
    def _normalize_result(cls, response):
        if isinstance(response, Mapping):
            structured = response.get("structured_response")
            if isinstance(structured, Mapping):
                return dict(structured)
            if cls.RESULT_KEYS.intersection(response):
                return dict(response)
            if not any(key in response for key in ("messages", "content", "response")):
                return dict(response)
        return parse_agent_json(response)

    @staticmethod
    def _validate_answer_type(result):
        answer_type = result.get("answer_type")
        if answer_type is None:
            return
        if answer_type not in {
            "core_point_hit", "core_point_missing", "unable_to_answer", "off_topic", "unclear",
        }:
            raise ValueError("QUESTION_EVALUATION_INVALID_ANSWER_TYPE")
        if answer_type == "unable_to_answer" and result.get("correctness") != "missing":
            raise ValueError("QUESTION_EVALUATION_INCONSISTENT_ANSWER_TYPE")
