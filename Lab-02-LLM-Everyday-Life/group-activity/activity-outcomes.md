# Activity Outcomes – Rupee Buddy

## The Problem
University students in Sri Lanka live on small, fixed monthly budgets (allowance, part-time pay or a scholarship). Most of their spending is many small cash and card payments: meals, bus and three-wheeler fares, printing, mobile data. They rarely track these because budgeting apps feel like accounting software: forms, categories, charts. By the last week of the month the money is gone and they don't know where it went.

## Target User
- First- and second-year university students living away from home
- Monthly budget of roughly Rs 20,000 – 40,000
- Comfortable chatting in English, Singlish or a mix of both
- Never stuck with a traditional budgeting app

## The Concept
**Rupee Buddy** is a chat-first spending buddy. Instead of filling in forms, the student just tells it what they spent, like they would text a friend:

> "lunch kottu 650 and bus back 80"

A local LLM turns this into structured expenses, and the app answers one simple question: **"How much can I safely spend today?"**

## Key Features
1. **Safe to spend today:** one number on the home screen. Bills are set aside first, and the rest of the budget is spread over the remaining days of the month.
2. **Log by chatting:** natural messages in English or Singlish, several expenses in one message, and "yesterday" handled correctly.
3. **"Can I afford it?":** ask before a bigger purchase (e.g. a Rs 2,500 concert ticket) and see how it changes the daily limit.
4. **Weekly insights:** spending by category, with a friendly flag when one category rises (e.g. coffee & snacks up Rs 280).
5. **Optional bank SMS import:** card payments detected from bank alert messages and approved with one tap. Messages are read on the device and never uploaded, and duplicates of chat entries are flagged.

## What Makes It Different
- No forms and no manual categories. Chatting is the main way to log spending.
- Understands local language and context (kottu, three-wheeler, "kalin dawase").
- One clear number instead of a dashboard of charts.
- Privacy-first: the language model runs locally (Ollama), so spending data stays on the device.

## Deliverables Produced
- App mock-up with 5 screens (see `../screenshots/01-home.png` to `05-import.png`)
- Working prototype of the core feature: `../prototype/parse_expense.py`