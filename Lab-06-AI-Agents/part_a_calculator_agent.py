"""
Lab 6 – Part A: Calculator Agent
A tool-using AI agent: Llama 3.2 (via Ollama) decides when to call a
calculator tool. The tool opens Windows Calculator, types the calculation
automatically, and returns the result to the agent.
"""
import ast
import json
import operator
import re
import subprocess
import time

import pyautogui
import pygetwindow as gw
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# ---------------------------------------------------------------- 4. Initialise the LLM
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# ---------------------------------------------------------------- safe maths evaluation
# Only numbers and + - * / ** % ( ) are allowed: no eval() of arbitrary code
OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}

def safe_eval(expression):
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](_eval(node.operand))
        raise ValueError("Only basic arithmetic is allowed")
    return _eval(ast.parse(expression, mode="eval").body)


# ---------------------------------------------------------------- 5. Calculator tool
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression such as '25 * 4' or '(120 + 30) / 5'.
    Opens Windows Calculator and types the calculation."""
    expression = expression.replace("×", "*").replace("÷", "/").replace("x", "*")

    try:
        result = safe_eval(expression)
    except Exception as e:
        return f"Error: could not calculate '{expression}' ({e})"

    # Open Windows Calculator and type the calculation into it
    try:
        subprocess.Popen("calc.exe")
        time.sleep(1.5)                                    # wait for the window to open
        windows = gw.getWindowsWithTitle("Calculator")
        if windows:
            windows[0].activate()
            time.sleep(0.5)
        pyautogui.press("esc")                             # clear any previous input
        pyautogui.write(expression.replace(" ", ""), interval=0.1)
        pyautogui.press("enter")
    except Exception as e:
        print(f"  (could not control Calculator: {e})")

    return f"{expression} = {result}"


# ---------------------------------------------------------------- 6. Register the tool with the LLM
tools = [calculator]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = (
    "You are a helpful assistant. When the user asks for a calculation, "
    "use the calculator tool. For anything else, answer normally without tools. "
    "After a tool returns a result, give the user a short final answer."
)



# ---------------------------------------------------------------- 7. Agent execution loop
def parse_text_tool_call(text):
    """Small models sometimes write the tool call as plain (even slightly broken) JSON
    text instead of a real tool call. Extract the tool name and arguments from it."""
    name = re.search(r'"name"\s*:\s*"([^"]*)"', text or "")
    params = re.search(r'parameters"\s*:\s*(\{.*?\})', text or "", re.S)
    if not name:
        return None
    try:
        args = json.loads(params.group(1)) if params else {}
    except json.JSONDecodeError:
        args = {}
    return name.group(1), args


def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)]

    for _ in range(max_steps):
        ai_message = llm_with_tools.invoke(messages)       # the LLM decides: answer or call a tool
        messages.append(ai_message)

        # 1) Proper tool call(s) -> run each tool and send the result back
        if ai_message.tool_calls:
            for call in ai_message.tool_calls:
                print(f"  [tool] {call['name']}({call['args']})")
                result = tool_map[call["name"]].invoke(call["args"])
                print(f"  [result] {result}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            continue

        # 2) Fallback: the tool call was written as text instead
        parsed = parse_text_tool_call(ai_message.content)
        if parsed:
            name, args = parsed
            if name in tool_map:
                print(f"  [tool, parsed from text] {name}({args})")
                result = tool_map[name].invoke(args)
                print(f"  [result] {result}")
                messages[-1] = AIMessage(content=f"I used the {name} tool.")
                messages.append(HumanMessage(content=f"Tool result: {result}. Now give the final answer."))
                return llm.invoke(messages).content            # final answer without tools
            # Not a real tool (e.g. "None") -> answer normally, without tools
            return llm.invoke(messages[:-1]).content

        # 3) Normal text answer -> done
        return ai_message.content

    return "Stopped: too many steps."

# ---------------------------------------------------------------- 8. Run and test
if __name__ == "__main__":
    print("Calculator Agent (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"Agent: {run_agent(user_input)}\n")