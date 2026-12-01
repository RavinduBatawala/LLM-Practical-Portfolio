"""
Lab 6 – Part B: AI Agent with Memory (SQLite)
Tools: calculator + memory_search.
Every user message is stored in a SQLite database, so the agent can recall
earlier information, even after the program is restarted.

Run with memory:     python part_b_memory_agent.py
Run without memory:  python part_b_memory_agent.py --no-memory
"""
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from part_a_calculator_agent import llm, calculator, parse_text_tool_call

DB_PATH = Path(__file__).resolve().parent / "memory.db"
USE_MEMORY = "--no-memory" not in sys.argv

STOP_WORDS = {"what", "is", "my", "the", "a", "an", "do", "you", "know", "i", "me",
              "about", "remember", "tell", "of", "your", "who", "am", "are", "where", "which"}


# ---------------------------------------------------------------- SQLite memory store
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memories ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " content TEXT NOT NULL,"
            " created_at TEXT NOT NULL)"
        )


def save_memory(text):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO memories (content, created_at) VALUES (?, ?)",
                     (text, datetime.now().isoformat(timespec="seconds")))


@tool
def memory_search(query: str) -> str:
    """Search what the user told you earlier (their name, preferences, facts about them)."""
    keywords = [w for w in re.findall(r"[a-zA-Z0-9]+", query.lower())
                if w not in STOP_WORDS and len(w) > 2]
    with sqlite3.connect(DB_PATH) as conn:
        rows = []
        if keywords:
            where = " OR ".join("LOWER(content) LIKE ?" for _ in keywords)
            rows = conn.execute(
                f"SELECT content, created_at FROM memories WHERE ({where}) "
                "AND content NOT LIKE '%?' "                     # questions are not facts
                "ORDER BY id DESC LIMIT 5", [f"%{k}%" for k in keywords]).fetchall()
        if not rows:   # nothing matched -> return the most recent statements instead
            rows = conn.execute("SELECT content, created_at FROM memories "
                                "WHERE content NOT LIKE '%?' "
                                "ORDER BY id DESC LIMIT 5").fetchall()
    if not rows:
        return "No memories stored yet."
    facts = "\n".join(f"- {content}" for content, created in rows)
    return f"Facts the user shared earlier:\n{facts}\nUse these facts to answer the user."


# ---------------------------------------------------------------- agent
tools = [calculator, memory_search] if USE_MEMORY else [calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a friendly assistant. Use the calculator tool for maths. "
    + ("If the user asks about themselves or something they told you before "
       "(e.g. their name), use the memory_search tool and answer from its results. "
       if USE_MEMORY else
       "You have no memory of earlier messages. ")
    + "If the user simply tells you something, reply briefly and naturally."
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
    init_db()
    print(f"Memory Agent – memory {'ON (SQLite: memory.db)' if USE_MEMORY else 'OFF'}"
          " (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"Agent: {run_agent(user_input)}\n")
            if USE_MEMORY:
                save_memory(user_input)    # store AFTER answering