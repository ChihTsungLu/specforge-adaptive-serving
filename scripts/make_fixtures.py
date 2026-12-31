"""Write the small hand-made fixtures in datasets/fixtures.

All text here was written for this repository. It imitates the shape of each
workload and is not taken from any dataset.
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "datasets" / "fixtures"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, command=None, call_id=None):
    message = {"role": "assistant", "content": text}
    if command:
        function = {"name": "run_shell", "arguments": {"command": command}}
        message["tool_calls"] = [{"id": call_id, "type": "function", "function": function}]
    return message


def tool(text, call_id):
    return {"role": "tool", "name": "run_shell", "tool_call_id": call_id, "content": text}


def agent(task, *steps):
    messages = [{"role": "system", "content": "You are a coding agent. Use the tools."}, user(task)]
    for number, (thought, command, output) in enumerate(steps):
        call_id = f"call_{number}"
        messages += [assistant(thought, command, call_id), tool(output, call_id)]
    return messages


CHAT = [
    [user("请用三句话介绍一下杭州西湖。")],
    [
        user("我想学做番茄炒蛋，需要准备什么？"),
        assistant("需要两个番茄、三个鸡蛋、少许盐和糖。"),
        user("先炒番茄还是先炒鸡蛋？为什么？"),
    ],
    [
        user("帮我想一个社区图书角的名字。"),
        assistant("可以叫“拾光书角”。"),
        user("有没有更活泼一点的？"),
        assistant("那就叫“翻翻乐”。"),
        user("好，请为“翻翻乐”写一句宣传语。"),
    ],
]
AGENT = [
    agent(
        "The function add() in calc.py returns the wrong result. Fix it.",
        ("Let me look at the file.", "cat calc.py", "def add(a, b):\n    return a - b\n"),
        ("The operator is wrong.", "sed -i 's/a - b/a + b/' calc.py", ""),
    ),
    agent(
        "Tests fail with an import error. Find the cause.",
        ("Run the tests.", "pytest -q", "ModuleNotFoundError: No module named 'yamll'"),
        ("Find the import.", "grep -rn yamll .", "./load.py:1:import yamll"),
    ),
    agent("List the TODO comments.", ("Search for them.", "grep -rn TODO .", "./app.py:7:# TODO")),
]
REASONING = [
    [user("A tank fills in 6 hours and drains in 9. With both open, when is it full? Explain.")],
    [user("How many three-digit numbers have digits that sum to 5? Reason step by step.")],
    [user("Prove or disprove: the product of any four consecutive integers plus 1 is a square.")],
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {"chinese_chat": CHAT, "coding_agent": AGENT, "long_reasoning": REASONING}
    for name, conversations in groups.items():
        rows = []
        for number, messages in enumerate(conversations):
            ends = [
                i
                for i in range(1, len(messages) + 1)
                if messages[i - 1]["role"] in ("user", "tool")
            ]
            rows.append(
                {
                    "id": f"synthetic/{name}/{number}",
                    "workload": name,
                    "messages": messages,
                    "tools": TOOLS if name == "coding_agent" else None,
                    "request_ends": ends,
                    "meta": {"origin": "synthetic"},
                }
            )
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (OUT / f"{name}.jsonl").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
