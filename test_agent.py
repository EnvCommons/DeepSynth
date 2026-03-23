"""
End-to-end agent test for the DeepSynth environment.

Connects to a running DeepSynth server, runs a GPT agent on one
easy (T=1) task, and logs rollouts to OpenReward.

Prerequisites:
- DeepSynth server running (python server.py)
- OPENAI_API_KEY and OPENREWARD_API_KEY set in .env or environment
"""

import asyncio
import json
import os

from dotenv import load_dotenv

load_dotenv()

from openai import AsyncOpenAI
from openreward import AsyncOpenReward, OpenReward
from openreward.api.environments.types import ToolCallError
from openreward.api.rollouts.serializers.base import (
    AssistantMessage,
    ToolCall,
    ToolResult,
    UserMessage,
)

ENV_NAME = "GeneralReasoning/DeepSynth"
SPLIT = "test"
MODEL_NAME = "gpt-5-mini"
MAX_TOOL_CALLS = 10
LOCAL_SERVER_URL = os.getenv("OR_ENVIRONMENTS_URL", "http://localhost:8081")


async def run_agent(
    label: str,
    or_client: OpenReward,
    oai_client: AsyncOpenAI,
    environment,
    task,
    tools,
    run_name: str,
):
    """Shared agent loop with rollout logging."""
    rollout = or_client.rollout.create(
        run_name=run_name,
        rollout_name=f"{run_name}_{task.task_spec['id']}",
        environment=ENV_NAME,
        split=SPLIT,
        task_spec=task.task_spec,
    )

    async with environment.session(
        task=task,
        secrets={
            "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
            "OPENREWARD_API_KEY": (
                os.getenv("OPENREWARD_API_KEY"),
                ["api.openreward.ai", "sessions.openreward.ai"],
            ),
        },
    ) as session:
        prompt = await session.get_prompt()
        prompt_text = prompt[0].text
        input_list = [{"role": "user", "content": prompt_text}]
        finished = False
        tool_call_count = 0

        rollout.log(message=UserMessage(content=prompt_text))

        while not finished:
            if tool_call_count >= MAX_TOOL_CALLS:
                print(f"[{label}] Hit max tool calls ({MAX_TOOL_CALLS}), stopping")
                break

            response = await oai_client.responses.create(
                model=MODEL_NAME,
                tools=tools,
                input=input_list,
            )

            input_list += response.output

            for item in response.output:
                if item.type == "function_call":
                    tool_call_count += 1
                    print(f"[{label}] Tool #{tool_call_count}: {item.name}")

                    rollout.log(
                        message=ToolCall(
                            name=item.name,
                            content=item.arguments,
                            call_id=item.call_id,
                        )
                    )

                    try:
                        tool_result = await session.call_tool(
                            item.name, json.loads(str(item.arguments))
                        )
                        reward = tool_result.reward
                        finished = tool_result.finished
                        result_text = tool_result.blocks[0].text
                    except ToolCallError as e:
                        print(f"[{label}] Tool error: {e}")
                        reward = 0.0
                        finished = False
                        result_text = f"Error: {e}"

                    input_list.append({
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": result_text,
                    })

                    rollout.log(
                        message=ToolResult(
                            content=result_text,
                            call_id=item.call_id,
                        ),
                        reward=reward,
                        is_finished=finished,
                    )

                    if finished:
                        print(f"[{label}] FINISHED! Reward: {reward:.4f}")
                        break

                elif hasattr(item, "text") and item.text:
                    rollout.log(message=AssistantMessage(content=item.text))

    print(f"[{label}] Task {task.task_spec['id']} complete ({tool_call_count} tool calls)")


async def main():
    print("=== DeepSynth End-to-End Agent Test ===")
    print(f"Model: {MODEL_NAME} | Max tool calls: {MAX_TOOL_CALLS}")
    print(f"Server: {LOCAL_SERVER_URL}")
    print()

    async_or = AsyncOpenReward()
    async_or.environments_base_url = LOCAL_SERVER_URL
    async_or.session_base_url = LOCAL_SERVER_URL

    or_client = OpenReward()
    oai_client = AsyncOpenAI()

    environment = async_or.environments.get(name=ENV_NAME)

    tasks = await environment.list_tasks(split=SPLIT)
    tools = await environment.list_tools(format="openai")

    # Pick an easy (T=1) task
    easy_tasks = [t for t in tasks if t.task_spec.get("difficulty") == 1]

    if not easy_tasks:
        print("No T=1 tasks found!")
        return

    print(f"Tasks available: {len(tasks)} total, {len(easy_tasks)} T=1 (easy)")
    print(f"Testing on: {easy_tasks[0].task_spec['id']}")
    print()

    await run_agent(
        "DEEPSYNTH",
        or_client,
        oai_client,
        environment,
        easy_tasks[0],
        tools,
        "deepsynth_test",
    )

    print()
    print("=== Test complete ===")


if __name__ == "__main__":
    asyncio.run(main())
