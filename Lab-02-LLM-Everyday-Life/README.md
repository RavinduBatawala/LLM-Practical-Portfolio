# Lab 02 – LLMs in Everyday Life: Rupee Buddy

## Laboratory Session
**Module:** PUSL3205 – Large Language Models and Generative AI
**Lab:** 02 – Applying LLMs to an Everyday Problem (Group Challenge)
**Challenge chosen:** Group 8 – Budget-Challenged Student
**Product:** Rupee Buddy, a chat-first spending buddy for university students

## Objective
- Identify a real everyday problem faced by a specific user group.
- Use an LLM as a creative partner to explore the problem and generate solution ideas.
- Design a product concept and an app mock-up.
- Build a small working prototype of the core LLM feature and evaluate how reliable it is.
- Reflect on what LLMs are good at, and where human judgement is still needed.

## Tasks and Implementation

### 1. Problem analysis
University students in Sri Lanka live on small fixed monthly budgets and spend in many small cash payments (meals, bus fares, printing, data). Traditional budgeting apps feel like accounting software, so students stop using them and run out of money before the month ends. Full analysis: [`group-activity/activity-outcomes.md`](group-activity/activity-outcomes.md).

### 2. Idea generation and selection
An LLM was used to brainstorm causes of the problem and possible solutions. Three directions were compared: a chat-based expense logger (A), a "safe to spend today" daily limit (B) and bank SMS import (C). The final concept combines **A + B**, with **C as an optional feature**. The process is described in [`group-activity/discussion-summary.md`](group-activity/discussion-summary.md).

### 3. App mock-up (5 screens)
| Screen | Purpose |
|--------|---------|
| Home | One clear number: how much is safe to spend today, with bills already set aside |
| Chat | Log spending by chatting in English or Singlish; several expenses in one message |
| Can I afford it? | Check a bigger purchase and see its effect on the daily limit |
| Weekly insights | Spending by category, with a flag when a category rises |
| Bank SMS import | Approve card payments found in bank alerts; read on device, duplicates flagged |

### 4. Prototype of the core feature
`prototype/parse_expense.py` uses a local LLM (**llama3.2:3b via Ollama**) to turn chat messages into structured JSON expenses, then recalculates the daily limit:

    daily limit = (monthly budget − bills set aside − spent so far) ÷ days left

Tested on four realistic messages, including Singlish ("kalin dawase coffee ekak 280 amathaka una" = "forgot yesterday's coffee, 280").

**How to run:**

    cd Lab-02-LLM-Everyday-Life/prototype
    pip install -r requirements.txt
    ollama pull llama3.2:3b
    python parse_expense.py

## Results and Evidence

### App mock-up
| Home | Chat | Can I afford it? |
|------|------|------------------|
| ![Home](screenshots/01-home.png) | ![Chat](screenshots/02-chat.png) | ![Afford](screenshots/03-afford.png) |

| Weekly insights | Bank SMS import |
|-----------------|-----------------|
| ![Insights](screenshots/04-insights.png) | ![Import](screenshots/05-import.png) |

### Prototype – three iterations
| Version | Change | Result |
|---------|--------|--------|
| v1 | Basic prompt asking for JSON | Only the **first** expense per message captured: missed "bus back 80" and "tea and bun 150" (total Rs 19,350) |
| v2 | Rule that a message can contain several expenses, plus one worked example | All real expenses captured, but the model **invented a Rs 100 expense** from "amathaka una" ("I forgot") and put coffee under Food (total Rs 19,680) |
| v3 | Category rule, plus a **code guardrail**: an amount is accepted only if it appears in the user's message | All 4 messages parsed correctly; no invented amounts (total Rs 19,580, new daily limit Rs 628) |

**v1:** ![v1](screenshots/06-prototype-v1.png)

**v2:** ![v2](screenshots/07-prototype-v2.png)

**v3:** ![v3](screenshots/08-prototype-v3.png)

The final parsed output is saved in `prototype/sample_output.json`.

## Observations
- **LLMs handle informal, mixed language well.** Even a small 3B model understood Singlish phrases like "kalin dawase" (yesterday) and local items like kottu and three-wheelers, with no special training. This is the main reason a chat interface is realistic for this product.
- **Prompt wording changes behaviour a lot.** One added rule and one example fixed the multi-expense problem in v1.
- **Fixing one problem can create another.** In v2 the model became too eager to find expenses and invented a Rs 100 amount. LLM output has to be re-tested after every prompt change.
- **Validation must happen in code, not only in the prompt.** The v3 guardrail (the amount must appear in the original message) guarantees the app can never log money the user didn't mention. For a finance app this matters more than any prompt instruction.
- **Challenges:** small local models are not fully consistent between runs; categories can be ambiguous (is tea "Food" or "Snacks & drinks"?); bank SMS import raises privacy concerns, which the design handles by processing on the device only.
- **Using an LLM as a creative partner** sped up brainstorming and reviewing, but its ideas were often generic. The useful decisions came from checking them against real student experience.

## Learning Outcomes
- Applied an LLM to a real everyday problem, from problem analysis through to a working prototype.
- Used an LLM as a brainstorming and review partner while keeping design decisions human-led.
- Designed a 5-screen mobile app concept centred on a single clear user need.
- Built structured-output extraction with a local LLM (JSON mode, Ollama) and improved it through prompt engineering (rules and a few-shot example).
- Identified LLM failure modes (missed items, hallucinated values) and added a code-level guardrail to control them.
- Understood the privacy benefit of running the model locally for personal financial data.