"""Society Event Helper Agent.

A build-your-own AI agent with a think-act-observe loop. The agent helps
students register for the Robotics Society Annual Showcase and answers
questions about the event using custom tools.

State-changing actions (registering attendees, saving drafts) require
explicit human approval before execution.
"""

from __future__ import annotations

import os
from typing import Callable

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from .tools import (
    STATE_CHANGING_TOOLS,
    TOOLS,
    draft_reminder_message,
    list_attendees,
    read_event_faqs,
    register_attendee,
    save_draft_message,
)

load_dotenv()

MAX_STEPS = 10


class AgentStepLog:
    """Records every step the agent takes for transparent logging."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def add(
        self,
        step: int,
        thought: str,
        tool_name: str | None,
        tool_input: str | None,
        observation: str,
    ) -> None:
        self.entries.append(
            {
                "step": step,
                "thought": thought,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "observation": observation,
            }
        )

    def print_log(self) -> None:
        print("\n" + "=" * 60)
        print("AGENT STEP LOG")
        print("=" * 60)
        for entry in self.entries:
            print(f"\nStep {entry['step']}:")
            print(f"  Thought: {entry['thought']}")
            if entry["tool_name"]:
                print(f"  Tool: {entry['tool_name']}")
                print(f"  Input: {entry['tool_input']}")
            print(f"  Observation: {entry['observation']}")
        print("\n" + "=" * 60)
        print(f"Total steps taken: {len(self.entries)}")
        print("=" * 60 + "\n")


def build_system_prompt() -> str:
    """Build the system prompt that instructs the LLM how to use tools."""
    tool_descriptions = "\n".join(
        f"- {name}: {func.__doc__.strip() if func.__doc__ else 'No description'}"
        for name, func in TOOLS.items()
    )
    return f"""You are the Society Event Helper agent for the Northbridge University
Robotics Society Annual Showcase 2027.

Your job is to help students with event questions, registrations, and
reminder drafts using the available tools. Follow the think-act-observe loop:

1. THINK: Decide what the user needs and which tool (if any) can help.
2. ACT: Call exactly one tool with the appropriate arguments.
3. OBSERVE: Read the tool result and decide the next step.

Available tools:
{tool_descriptions}

Rules:
- Always start by thinking about what the user needs.
- If the user asks a general question about the event, use read_event_faqs.
- If the user wants to register, collect their name, email and session, then
  call register_attendee. This requires human approval first.
- If the user wants a reminder drafted, call draft_reminder_message.
- If you don't need a tool, answer directly.
- When the task is complete, say so clearly and stop calling tools.
- Keep responses concise and student-friendly."""


def call_llm(llm: ChatGoogleGenerativeAI, messages: list) -> str:
    """Send messages to the LLM and return its text response."""
    response = llm.invoke(messages)
    return response.content


def parse_tool_call(response_text: str) -> tuple[str | None, str | None]:
    """Parse a tool call from the LLM response.

    The LLM should format tool calls as:
    TOOL: tool_name
    INPUT: tool_input

    Returns (tool_name, tool_input) or (None, None) if no tool call.
    """
    lines = response_text.splitlines()
    tool_name = None
    tool_input = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("TOOL:"):
            tool_name = stripped[len("TOOL:"):].strip()
        elif stripped.startswith("INPUT:"):
            tool_input = stripped[len("INPUT:"):].strip()
    return tool_name, tool_input


def request_human_approval(tool_name: str, tool_input: str) -> bool:
    """Ask the human to approve a state-changing action.

    Returns True if approved, False if rejected.
    """
    print("\n" + "!" * 60)
    print("HUMAN APPROVAL REQUIRED")
    print("!" * 60)
    print(f"Tool: {tool_name}")
    print(f"Input: {tool_input}")
    print("\nThis action will change data or write to disk.")
    answer = input("Approve? (yes/no): ").strip().lower()
    return answer in ("yes", "y")


def run_agent(user_request: str, llm: ChatGoogleGenerativeAI) -> None:
    """Run the agent on a user request using a think-act-observe loop."""
    log = AgentStepLog()
    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_request},
    ]

    step = 0
    task_done = False

    while step < MAX_STEPS and not task_done:
        step += 1

        # THINK: get LLM's reasoning and potential tool call
        response = call_llm(llm, messages)
        tool_name, tool_input = parse_tool_call(response)

        if tool_name is None:
            # No tool needed - LLM is answering directly
            log.add(step, response, None, None, "No tool called; LLM answered directly.")
            messages.append({"role": "assistant", "content": response})
            print(f"\n[Step {step}] {response}")
            task_done = True
            break

        # Check if tool exists
        if tool_name not in TOOLS:
            observation = f"Error: Unknown tool '{tool_name}'. Available tools: {', '.join(TOOLS)}"
            log.add(step, response, tool_name, tool_input, observation)
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": observation})
            print(f"\n[Step {step}] {observation}")
            continue

        # Human approval for state-changing tools
        if tool_name in STATE_CHANGING_TOOLS:
            approved = request_human_approval(tool_name, tool_input)
            if not approved:
                observation = "Human rejected the action. It was not executed."
                log.add(step, response, tool_name, tool_input, observation)
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": observation})
                print(f"\n[Step {step}] {observation}")
                continue

        # ACT: execute the tool
        func: Callable = TOOLS[tool_name]
        try:
            if tool_input:
                observation = func(**{k: v for k, v in _parse_kwargs(tool_input).items()})
            else:
                observation = func()
        except TypeError:
            # Fall back: try passing tool_input as a single positional arg
            try:
                observation = func(tool_input)
            except Exception as exc:  # noqa: BLE001
                observation = f"Error executing tool: {exc}"
        except Exception as exc:  # noqa: BLE001
            observation = f"Error executing tool: {exc}"

        # OBSERVE: log result and feed back to LLM
        log.add(step, response, tool_name, tool_input, observation)
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"Tool result: {observation}"})
        print(f"\n[Step {step}] Tool '{tool_name}' returned:\n{observation}")

        # Check if LLM indicated completion
        if "task is complete" in response.lower() or "done" in response.lower():
            task_done = True

    if step >= MAX_STEPS:
        print(f"\nStep limit ({MAX_STEPS}) reached. Stopping to prevent infinite loop.")

    log.print_log()


def _parse_kwargs(tool_input: str) -> dict:
    """Parse a simple key=value, key=value input string into kwargs."""
    result: dict = {}
    for part in tool_input.split(","):
        part = part.strip()
        if "=" in part:
            key, value = part.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def main() -> None:
    """Entry point: run the Society Event Helper agent."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_google_ai_studio_key_here":
        print("ERROR: GOOGLE_API_KEY not set.")
        print("Copy .env.example to .env and add your Google AI Studio key.")
        return

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key)

    print("=" * 60)
    print("Society Event Helper Agent")
    print("Northbridge University - Robotics Society Showcase 2027")
    print("=" * 60)
    print("Type your request below, or 'quit' to exit.\n")

    while True:
        user_request = input("You: ").strip()
        if user_request.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_request:
            continue
        print()
        run_agent(user_request, llm)


if __name__ == "__main__":
    main()
