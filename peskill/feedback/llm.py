"""证据约束的大模型反馈（可选）。

只把结构化的诊断证据交给大模型，并要求它仅做口语化改写、不得新增判断。
默认不调用任何模型；接入时传入一个 `complete(prompt) -> str` 函数即可，
例如封装 Claude API 或其他大模型接口。
"""
from __future__ import annotations

import json
from typing import Callable

SYSTEM_RULES = (
    "你是羽毛球教练助手。下面是系统根据视频测得的结构化诊断证据。"
    "请用亲切、简洁的中文向学生解释问题和练习方法。"
    "严格要求：只能使用证据中出现的问题、数值和练习方法；不得新增任何证据中没有的技术判断；"
    "不得改变数值；如果证据中没有问题，就只给出鼓励。"
)


def build_grounded_prompt(report: dict, max_issues: int = 3) -> str:
    evidence = {
        "动作": report["stroke_name"],
        "总分": report["total"],
        "问题": [{k: it[k] for k in ("phase_name", "name", "value", "unit", "range", "cause", "drill",
                                       "evidence_frame")} for it in report["issues"][:max_issues]],
    }
    return SYSTEM_RULES + "\n\n证据：\n" + json.dumps(evidence, ensure_ascii=False, indent=2)


def rephrase(report: dict, complete: Callable[[str], str] | None = None) -> str:
    from peskill.feedback.report import render_text
    if complete is None:
        return render_text(report)
    return complete(build_grounded_prompt(report))
