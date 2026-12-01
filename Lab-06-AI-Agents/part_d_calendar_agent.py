"""
Lab 6 – Part D: Google Calendar Agent
Tools: get_schedule (read events for a day) and create_event (with user approval).
First run opens a browser window to sign in to Google (OAuth); the login is then
saved in token.json (ignored by git).
"""
from datetime import datetime, timedelta
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from part_a_calculator_agent import llm, parse_text_tool_call

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS = BASE_DIR / "credentials.json"
TOKEN = BASE_DIR / "token.json"
SCOPES = ["https://www.googleapis.com/auth/calendar"]
TIMEZONE = "Asia/Colombo"


# ---------------------------------------------------------------- Google authentication (OAuth)
def get_calendar_service():
    creds = None
    if TOKEN.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS), SCOPES)
            creds = flow.run_local_server(port=0)          # opens the browser to sign in
        TOKEN.write_text(creds.to_json())
    return build("calendar", "v3", credentials=creds)


def parse_date(date_text):
    if not date_text or date_text.lower() == "today":
        return datetime.now().date()
    if date_text.lower() == "tomorrow":
        return datetime.now().date() + timedelta(days=1)
    return datetime.strptime(date_text, "%Y-%m-%d").date()


def parse_time(time_text):
    for fmt in ("%H:%M", "%I:%M %p", "%I %p", "%I:%M%p", "%I%p"):
        try:
            return datetime.strptime(time_text.strip().upper(), fmt).time()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised time: {time_text}")


# ---------------------------------------------------------------- tools
@tool
def get_schedule(date: str = "today") -> str:
    """List the Google Calendar events for a day. date is 'today', 'tomorrow' or YYYY-MM-DD."""
    day = parse_date(date)
    start = datetime.combine(day, datetime.min.time()).astimezone()
    end = start + timedelta(days=1)

    events = get_calendar_service().events().list(
        calendarId="primary", timeMin=start.isoformat(), timeMax=end.isoformat(),
        singleEvents=True, orderBy="startTime").execute().get("items", [])

    if not events:
        return f"No events on {day:%A %d %B %Y}."
    lines = []
    for e in events:
        s = e["start"].get("dateTime", e["start"].get("date"))
        when = datetime.fromisoformat(s).astimezone().strftime("%I:%M %p") if "T" in s else "All day"
        lines.append(f"- {when}: {e.get('summary', '(no title)')}")
    return f"Events on {day:%A %d %B %Y}:\n" + "\n".join(lines)


@tool
def create_event(title: str, date: str, start_time: str, duration_minutes: int = 60) -> str:
    """Create a Google Calendar event. date is 'today', 'tomorrow' or YYYY-MM-DD;
    start_time like '15:00' or '3 PM'; duration in minutes."""
    start = datetime.combine(parse_date(date), parse_time(start_time))
    end = start + timedelta(minutes=int(duration_minutes))

    # Human-in-the-loop: ask before changing the real calendar
    print(f"\n  >> Create event '{title}' on {start:%A %d %B %Y}, "
          f"{start:%I:%M %p} - {end:%I:%M %p}?")
    if input("  >> Approve? (y/n): ").strip().lower() != "y":
        return "The user did NOT approve, so the event was not created."

    event = get_calendar_service().events().insert(calendarId="primary", body={
        "summary": title,
        "start": {"dateTime": start.isoformat(), "timeZone": TIMEZONE},
        "end": {"dateTime": end.isoformat(), "timeZone": TIMEZONE},
    }).execute()
    return f"Event created: '{title}' on {start:%A %d %B %Y} at {start:%I:%M %p}. Link: {event.get('htmlLink')}"


tools = [get_schedule, create_event]
tool_map = {t.name: t for t in tools}
llm_with_tools = llm.bind_tools(tools)


def system_prompt():
    now = datetime.now()
    return (
        f"You are a calendar assistant. Today is {now:%A, %Y-%m-%d} and the time is {now:%H:%M} "
        f"(timezone {TIMEZONE}). Use get_schedule to check events and create_event to add events. "
        "Convert dates to YYYY-MM-DD and times to HH:MM (24-hour) when calling tools. "
        "After a tool returns, give a short final answer."
    )


def run_agent(user_input, max_steps=5):
    messages = [SystemMessage(content=system_prompt()), HumanMessage(content=user_input)]

    for _ in range(max_steps):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if ai_message.tool_calls:
            for call in ai_message.tool_calls:
                print(f"  [tool] {call['name']}({call['args']})")
                try:
                    result = tool_map[call["name"]].invoke(call["args"])
                except Exception as e:
                    result = f"Tool error: {e}"
                print(f"  [result] {result}")
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            continue

        parsed = parse_text_tool_call(ai_message.content)
        if parsed:
            name, args = parsed
            if name in tool_map:
                print(f"  [tool, parsed from text] {name}({args})")
                try:
                    result = tool_map[name].invoke(args)
                except Exception as e:
                    result = f"Tool error: {e}"
                print(f"  [result] {result}")
                messages[-1] = AIMessage(content=f"I used the {name} tool.")
                messages.append(HumanMessage(content=f"Tool result: {result}. Now give the final answer."))
                return llm.invoke(messages).content
            return llm.invoke(messages[:-1]).content

        return ai_message.content

    return "Stopped: too many steps."


if __name__ == "__main__":
    print("Calendar Agent (type 'exit' to quit)\n")
    get_calendar_service()          # sign in once at start-up
    print("Signed in to Google Calendar.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            print(f"Agent: {run_agent(user_input)}\n")