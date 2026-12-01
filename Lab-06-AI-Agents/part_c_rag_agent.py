"""
Lab 6 – Part C: RAG-powered AI Agent
Tools: calculator, memory_search (SQLite) and rag_search (Lab 5 university RAG).
"""
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# Make the Lab 5 RAG code importable
LAB5_DIR = Path(__file__).resolve().parent.parent / "Lab-05-RAG-Pipeline"
sys.path.insert(0, str(LAB5_DIR))
from rag_pipeline import ask_university                     # Lab 5: retrieval + rerank + grounded answer

from part_a_calculator_agent import llm, calculator, parse_text_tool_call
from part_b_memory_agent import memory_search, save_memory, init_db


@tool
def rag_search(question: str) -> str:
    """Search the university knowledge base (NSBM Computing handbook, PUSL3205 lab sheets
    and assessment brief) for information about degrees, modules, labs, deadlines and
    assessments. Pass the user's complete question exactly as they asked it,
    without shortening or rewording it."""
    result = ask_university(question)
    sources = ", ".join(f"{s['document']} p.{s['page']}" for s in result["sources"])
    return f"{result['answer']}\n(Sources: {sources})"


tools = [calculator, memory_search, rag_search]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a University AI Assistant with three tools:\n"
    "- rag_search: for ANY question about the university, degrees, modules, labs, "
    "assessments or deadlines.\n"
    "- memory_search: for questions about the user (e.g. their name) or what they said before.\n"
    "- calculator: for arithmetic.\n"
    "Do not use tools for greetings or when the user is simply telling you something. "
    "Never invent university information: answer only from rag_search results and keep "
    "the source names. Give short, clear final answers."
)


def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]

    for _ in range(max_steps):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if ai_message.tool_calls:
            for call in ai_message.tool_calls:
                args = call["args"]
                if call["name"] == "rag_search":
                    args = {"question": user_input}        # always search with the user's own words
                print(f"  [tool] {call['name']}({args})")
                result = tool_map[call["name"]].invoke(args)
                print(f"  [result] {str(result)[:300]}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            continue

        parsed = parse_text_tool_call(ai_message.content)
        if parsed:
            name, args = parsed
            if name in tool_map:
                if name == "rag_search":
                    args = {"question": user_input}
                print(f"  [tool, parsed from text] {name}({args})")
                result = tool_map[name].invoke(args)
                print(f"  [result] {str(result)[:300]}")
                messages[-1] = AIMessage(content=f"I used the {name} tool.")
                messages.append(HumanMessage(content=f"Tool result: {result}. Now give the final answer."))
                return llm.invoke(messages).content
            return llm.invoke(messages[:-1]).content

        return ai_message.content

    return "Stopped: too many steps."


if __name__ == "__main__":
    init_db()
    print("University RAG Agent (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"Agent: {run_agent(user_input)}\n")
            save_memory(user_input)