"""
Rupee Buddy - prototype expense parser
Turns a casual chat message (English or Singlish) into structured expenses
using a local LLM through Ollama, then updates the "safe to spend" limit.
"""
import json
import ollama

MODEL = "llama3.2:3b"
CATEGORIES = ["Food", "Transport", "Snacks & drinks", "Printing", "Shopping", "Bills", "Other"]

# Example month for the demo
MONTHLY_BUDGET = 30000   # Rs
BILLS_RESERVED = 1000    # data package etc., set aside first
SPENT_SO_FAR = 18300     # before today's messages
DAYS_LEFT = 15           # including today

SYSTEM_PROMPT = f"""You are the expense parser for Rupee Buddy, a budgeting app for university students in Sri Lanka.
Read the user's message and extract EVERY expense they mention.
Messages may be in English, Sinhala written in English letters (Singlish), or a mix.
Amounts are in Sri Lankan rupees.
Return ONLY JSON in this exact shape:
{{"expenses": [{{"item": "short name", "amount": 0, "category": "one of {CATEGORIES}", "day": "today or yesterday"}}]}}
Rules:
- A single message often contains SEVERAL expenses joined by "and", "then", commas or "saha". Every number with an item is a separate expense. List each one.
- Coffee, tea, snacks and short eats are "Snacks & drinks". Meals like rice and curry, kottu or lunch are "Food".
- amount is a number with no "Rs" and no commas.
- If the user says yesterday (or "iye" / "kalin dawase"), day is "yesterday", otherwise "today".
- If no expense is mentioned, return {{"expenses": []}}.
- Do not invent expenses that are not in the message.

Example:
User: "rice and curry 400 and three wheeler 300"
{{"expenses": [{{"item": "rice and curry", "amount": 400, "category": "Food", "day": "today"}}, {{"item": "three wheeler", "amount": 300, "category": "Transport", "day": "today"}}]}}"""

TEST_MESSAGES = [
    "lunch kottu 650 and bus back 80",
    "kalin dawase coffee ekak 280 amathaka una",
    "printed my lab sheets for 120, then tea and bun 150",
    "didn't spend anything else today",
]


def parse_message(message):
    """Ask the LLM to turn one chat message into a list of expenses."""
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        format="json",
        options={"temperature": 0},
    )
    raw = response["message"]["content"]

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        print("  Model did not return valid JSON:", raw)
        return []

    # Check every field, because the LLM output cannot be trusted blindly
    expenses = []
    for e in data.get("expenses", []):
        try:
            amount = float(str(e.get("amount", 0)).replace(",", "").replace("Rs", "").strip())
        except ValueError:
            continue
        if amount <= 0:
            continue
        # Guardrail: the amount must actually appear in the user's message
        if str(int(round(amount))) not in message.replace(",", ""):
            print(f"  (ignored made-up amount Rs {int(round(amount))} for '{e.get('item')}')")
            continue
        category = e.get("category", "Other")
        if category not in CATEGORIES:
            category = "Other"
        day = "yesterday" if str(e.get("day", "")).lower() == "yesterday" else "today"
        expenses.append({
            "item": str(e.get("item", "item")).strip(),
            "amount": int(round(amount)),
            "category": category,
            "day": day,
        })
    return expenses


def daily_limit(spent):
    """Money left after bills, spread over the remaining days."""
    return (MONTHLY_BUDGET - BILLS_RESERVED - spent) / DAYS_LEFT


def main():
    spent = SPENT_SO_FAR
    print(f"Daily limit before today: Rs {daily_limit(spent):,.0f}\n")

    results = []
    for msg in TEST_MESSAGES:
        print(f'User: "{msg}"')
        expenses = parse_message(msg)
        if not expenses:
            print("  -> No expenses found")
        for e in expenses:
            print(f"  -> {e['item']:<20} Rs {e['amount']:>6,}  [{e['category']}, {e['day']}]")
            spent += e["amount"]
        results.append({"message": msg, "expenses": expenses})
        print()

    print(f"Total spent this month: Rs {spent:,}")
    print(f"New daily limit for the rest of the month: Rs {daily_limit(spent):,.0f}")

    with open("sample_output.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved results to sample_output.json")


if __name__ == "__main__":
    main()