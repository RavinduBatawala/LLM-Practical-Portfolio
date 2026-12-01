"""
Lab 6 – Part A Exercise: Multi-Tool Agent
The agent chooses between six tools:
calculator, date/time, Notepad, file search, file creation and system information.
"""
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import psutil
import pyautogui
import pygetwindow as gw
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# Reuse the LLM, calculator tool and text-tool-call parser from Part A
from part_a_calculator_agent import llm, calculator, parse_text_tool_call


@tool
def get_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("Today is %A, %d %B %Y. The time is %I:%M %p.")


@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text into it."""
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    windows = [w for w in gw.getAllWindows() if "Notepad" in w.title]
    if windows:
        windows[-1].activate()
        time.sleep(0.5)
    pyautogui.write(text, interval=0.05)
    return f"Opened Notepad and wrote: {text}"


@tool
def search_files(directory: str, pattern: str) -> str:
    """Search a directory (and its subfolders) for files matching a name or extension,
    e.g. pattern '*.pdf' or 'report'."""
    folder = Path(directory)
    if not folder.is_dir():
        return f"Directory not found: {directory}"
    if "*" not in pattern:
        pattern = f"*{pattern}*"
    matches = [str(p) for p in folder.rglob(pattern) if p.is_file()]
    if not matches:
        return f"No files matching '{pattern}' in {directory}"
    shown = "\n".join(matches[:20])
    more = f"\n... and {len(matches) - 20} more" if len(matches) > 20 else ""
    return f"Found {len(matches)} file(s):\n{shown}{more}"


@tool
def create_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with the given content in the given directory."""
    folder = Path(directory)
    if not folder.is_dir():
        return f"Directory not found: {directory}"
    path = folder / filename
    if path.exists():
        return f"File already exists, not overwritten: {path}"
    path.write_text(content, encoding="utf-8")
    return f"Created {path} with content: {content}"


@tool
def system_info() -> str:
    """Get this computer's specifications: operating system, processor and memory."""
    mem = psutil.virtual_memory()
    return (
        f"OS: {platform.system()} {platform.release()} (version {platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"CPU cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical\n"
        f"Memory: {mem.total / 1e9:.1f} GB total, {mem.available / 1e9:.1f} GB available"
    )


tools = [calculator, get_datetime, open_notepad, search_files, create_file, system_info]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a helpful desktop assistant with tools for: calculations, the current date "
    "and time, writing text in Notepad, searching for files, creating text files, and "
    "showing computer specifications. Use a tool only when the request needs it. "
    "After a tool returns a result, give the user a short, clear final answer based on it."
)


def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]

    for _ in range(max_steps):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if ai_message.tool_calls:
            for call in ai_message.tool_calls:
                print(f"  [tool] {call['name']}({call['args']})")
                result = tool_map[call["name"]].invoke(call["args"])
                print(f"  [result] {result}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            continue

        parsed = parse_text_tool_call(ai_message.content)
        if parsed:
            name, args = parsed
            if name in tool_map:
                print(f"  [tool, parsed from text] {name}({args})")
                result = tool_map[name].invoke(args)
                print(f"  [result] {result}")
                messages[-1] = AIMessage(content=f"I used the {name} tool.")
                messages.append(HumanMessage(content=f"Tool result: {result}. Now give the final answer."))
                return llm.invoke(messages).content
            return llm.invoke(messages[:-1]).content

        return ai_message.content

    return "Stopped: too many steps."


if __name__ == "__main__":
    print("Multi-Tool Agent (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"Agent: {run_agent(user_input)}\n")