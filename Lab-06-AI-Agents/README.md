# Lab 06 – Building Tool-Using AI Agents with Ollama

## Laboratory Session
**Lab 6:** Building a Tool-Using AI Agent with Ollama
**Tools:** Python, LangChain, Ollama (Llama 3.2 3B, local), PyAutoGUI, SQLite, ChromaDB (Lab 5 RAG), Google Calendar API (OAuth 2.0), Docker, n8n

## Objective
Build AI agents that **decide which tool to use** to complete a request, then extend them step by step: desktop automation tools (A), long-term memory (B), a RAG knowledge base (C), Google Calendar actions (D), and a no-code agent workflow in n8n (E). All language-model reasoning runs locally on Llama 3.2 3B.

## Tasks and Implementation

### How the agents work (Parts A–D)
```
User request
     │
     ▼
Llama 3.2 3B (with tool descriptions) ──► answer directly ─────────────► Final answer
     │
     └─► tool call {name, arguments} ─► Python runs the tool ─► result returned
                                                                      │
                                         LLM reads result ◄───────────┘
```
Each agent uses the same loop: the LLM either answers or requests a tool. The program runs the tool, sends the result back, and repeats until the LLM gives a final answer (maximum 5 steps).

| Part | File | Tools | What it shows |
|---|---|---|---|
| **A** | `part_a_calculator_agent.py` | `calculator` | Opens **Windows Calculator** and types the calculation automatically (PyAutoGUI). Uses a safe AST-based evaluator instead of `eval()` |
| **A – Exercise** | `part_a_multi_tool_agent.py` | calculator, `get_datetime`, `open_notepad`, `search_files`, `create_file`, `system_info` | The agent chooses between 6 tools and fills in their arguments from plain English |
| **B** | `part_b_memory_agent.py` | calculator, `memory_search` | Every user message is stored in **SQLite** (`memory.db`); memory survives restarts. `--no-memory` runs the same agent without memory, for comparison |
| **C** | `part_c_rag_agent.py` | calculator, memory_search, `rag_search` | `rag_search` reuses the **Lab 5 RAG pipeline** (8 university PDFs, reranking, cited answers) |
| **D** | `part_d_calendar_agent.py` | `get_schedule`, `create_event` | Reads and creates **Google Calendar** events through the Calendar API (OAuth 2.0). **Every new event needs the user's approval (y/n)** before it is created |
| **E** | `n8n/lab6_university_assistant.json` | Ollama chat model, Simple Memory, Google Calendar "Get many events" and "Create event" | The same kind of agent built **without code** in n8n (Docker), using the local Ollama model via `host.docker.internal:11434` |

**Security:** `credentials.json`, `token.json` and `memory.db` are excluded through `.gitignore`. The exported n8n workflow contains credential names only, not secrets.

## Results and Evidence

### Part A – Calculator agent
| 25 × 4 | (120 + 30) / 5 |
|---|---|
| ![Calculator 1](screenshots/part_a_calculator.png) | ![Calculator 2](screenshots/part_a_calculator_2.png) |

### Part A – Multi-tool exercise (all 6 lab-sheet queries)
| Query | Tool chosen | Result |
|---|---|---|
| Calculate 25 × 4 | calculator | 100 ✅ |
| What is the date today? | get_datetime | Tuesday, 1 December 2026 ✅ |
| Open Notepad and write Hello Students | open_notepad | Text typed into Notepad ✅ |
| Find all PDF files in `…\Lab-05-RAG-Pipeline\docs` | search_files (`*.pdf`) | 8 files found ✅ |
| Create test.txt with Hello World | create_file | File created ✅ |
| Show my computer specifications | system_info | Windows 11, 10 cores / 16 threads, 16.9 GB RAM ✅ |

![Multi-tool 1](screenshots/part_a_multi_tool_1.png)
![Multi-tool 2](screenshots/part_a_multi_tool_2.png)

### Part B – Memory
| Without memory | With memory (SQLite) |
|---|---|
| "What is my name?" → *"I don't have any information about your name"* | → *"Your name is Ravindu."* |
| — | After restarting the program: "What do I study?" → *Data Science at NSBM* |

![Memory](screenshots/part_b_memory_1.png)

### Part C – RAG-powered agent
| Question | Tool | Answer |
|---|---|---|
| When is the deadline for the practical portfolio? | rag_search | **3/12/2026, 16:00 SL time** (with sources) |
| What is my name? | memory_search | **Ravindu** |
| Which foreign universities has the Faculty partnered with? | rag_search | Dublin, Plymouth, Victoria |
| If the practical is 20% and the coursework 30%, what is the total? | calculator | 50% |
| Which dataset is used in the tiny Transformer lab? | rag_search | TinyStories |

![RAG agent 1](screenshots/part_c_rag_agent_final_1.png)
![RAG agent 2](screenshots/part_c_rag_agent_final_2.png)

### Part D – Google Calendar agent (with approval)
| Event created and approved | Approval declined | Event in Google Calendar |
|---|---|---|
| ![D1](screenshots/part_d_calendar_1.png) | ![D2](screenshots/part_d_calendar_2.png) | ![D3](screenshots/part_d_google_calendar.png) |

### Part E – n8n workflow
![n8n workflow](screenshots/part_e_n8n_workflow.png)

| n8n agent with memory | Creating an event | Reading events |
|---|---|---|
| ![E1](screenshots/part_e_n8n_agent_memory.png) | ![E2](screenshots/part_e_n8n_create_event.png) | ![E3](screenshots/part_e_n8n_get_events.png) |

![Google Calendar after n8n](screenshots/part_e_google_calendar.png)

## Observations
- **Tool selection worked well when a tool was needed.** All 6 multi-tool queries, all RAG questions and all calendar requests were routed to the correct tool, with correct arguments taken from natural language (folder paths, file patterns, dates, times).
- **The small model over-uses tools.** Llama 3.2 3B tends to call a tool whenever tools are available. It called the calculator for *"my name is Ravindu"* (inventing the argument `25 * 4`), called memory search when the user was only stating a fact, and called the RAG tool for *"Hello!"*. The tools handled these safely, but larger models are more reliable at deciding *when not* to use a tool.
- **Memory makes the agent personal, but storing everything adds noise.** SQLite memory survived restarts. However, saving every message stored questions and greetings ("Hello!") alongside real facts. A better design would store only information worth remembering.
- **RAG + memory + tools combine well.** The Part C agent answered university questions from documents with sources, personal questions from memory, and arithmetic with the calculator, all in one conversation.
- **Safety belongs in the code, not in the model.** In Part D, the user declined an event and the code correctly did not create it, but the model's final message invented a reason (*"it conflicts with an existing event"*). Approval steps and checks must be enforced by the program; the LLM's explanation cannot be trusted.
- **n8n made the same agent much faster to build**, with credentials, memory and tools configured visually, but gives less control than code (e.g. no approval step before creating an event in this workflow).

**Challenges encountered and fixes**
| Problem | Cause | Fix |
|---|---|---|
| Agent printed JSON like `{"name":"calculator",""parameters":…}` instead of running the tool | The 3B model sometimes writes the tool call as text (even with broken JSON), so Ollama does not recognise it | Added a fallback parser that extracts the tool name and arguments from the text and runs the tool ([screenshot](screenshots/part_a_text_tool_call_issue.png)) |
| RAG agent said the deadline was "not specified" | The model rewrote the question into short keywords, which retrieved the wrong chunks | The code always passes the **user's original question** to `rag_search` |
| "What is my name?" failed although the name was stored | The memory returned recent *questions* instead of facts, and the model misread the result format | Questions are excluded from memory search; results are returned as a clear list of facts |
| Calendar showed 09:30 AM instead of 3:00 PM | The Google API returns UTC times | Converted to local time with `.astimezone()` ([screenshot](screenshots/part_d_calendar_timezone_fixed.png)) |
| Google Cloud console blocked | Google requires 2-Step Verification for Cloud access | Enabled 2-Step Verification and signed in again |
| n8n error *"model 'llama3.2' not found"* | The model name needs its exact tag | Selected `llama3.2:3b` ([screenshot](screenshots/part_e_model_name_error.png)) |
| n8n could not reach Ollama via `localhost` | n8n runs inside Docker, where `localhost` is the container | Used `http://host.docker.internal:11434` |
| A "(No title)" event appeared in the calendar | Testing the *Create event* node with its default values created a real event | Deleted it, and switched the fields to "defined by the model". Testing action tools has real side effects |

## Learning Outcomes
- Understood the **agent loop**: an LLM that reasons about which tool to call, observes the result and continues until it can answer.
- Built tools with clear descriptions and typed arguments, and learned that the **tool description is part of the prompt** the model relies on.
- Added **long-term memory** with SQLite and saw how memory design affects answer quality.
- Combined **RAG with an agent**, so the agent can answer from documents while still using other tools.
- Integrated an external API securely with **OAuth 2.0**, keeping secrets out of version control.
- Learned to apply **human-in-the-loop approval** for actions with real-world effects.
- Built the same kind of agent visually in **n8n** with Docker, and compared low-code automation with code.
- Saw the practical limits of a **3B local model** (over-calling tools, malformed tool calls, inaccurate summaries) and how deterministic code can work around them.

**Lab-sheet exercise – Intelligent University Assistant:** the chat interface, AI agent, RAG retrieval (Part C), calendar checking, approval before creating events (Part D) and memory are implemented. Google Sheets student records, Google Docs generation and Gmail notifications are **not** implemented; they would be added to the n8n workflow as further tool nodes using the same Google OAuth setup.

## How to Run
```powershell
# uses the Lab 5 environment (Part C imports the Lab 5 RAG pipeline)
..\Lab-05-RAG-Pipeline\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b

python part_a_calculator_agent.py
python part_a_multi_tool_agent.py
python part_b_memory_agent.py            # add --no-memory to compare
python part_c_rag_agent.py               # needs the Lab 5 index (python ..\Lab-05-RAG-Pipeline\ingest_folder.py)
python part_d_calendar_agent.py          # needs credentials.json from Google Cloud (Desktop OAuth client)
```
**n8n (Part E):**
```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -e GENERIC_TIMEZONE=Asia/Colombo -e TZ=Asia/Colombo -e N8N_ENFORCE_SETTINGS_FILE_PERMISSIONS=true -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```
Open http://localhost:5678 → **Import JSON** → `n8n/lab6_university_assistant.json`, then connect your own Ollama and Google Calendar credentials.

## Folder Contents
```
Lab-06-AI-Agents/
├── README.md
├── requirements.txt
├── part_a_calculator_agent.py
├── part_a_multi_tool_agent.py
├── part_b_memory_agent.py
├── part_c_rag_agent.py
├── part_d_calendar_agent.py
├── n8n/
│   └── lab6_university_assistant.json
├── screenshots/
└── (credentials.json, token.json, memory.db – local only, git-ignored)
```