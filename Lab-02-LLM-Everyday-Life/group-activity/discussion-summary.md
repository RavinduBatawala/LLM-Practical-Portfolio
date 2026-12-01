# Discussion Summary – Development Process

## 1. Choosing the Challenge
From the list of challenge groups, Group 8 (Budget-Challenged Student) was chosen because it is a problem I see daily as a university student, so the needs of the user could be judged from real experience.

## 2. Exploring the Problem with an LLM
An LLM was used as a brainstorming partner. It was asked to list the reasons students fail to track spending and the typical expenses of a Sri Lankan university student. Its suggestions were then checked against my own experience. Useful points were kept (many small cash payments, forms feel like effort) and generic ones dropped.

## 3. Generating and Selecting Ideas
Several directions were compared:
- **A:** a chat-based expense logger
- **B:** a "safe to spend today" daily limit
- **C:** automatic import from bank SMS alerts

A on its own still leaves the student asking "so can I spend?", and B needs data to work. The final concept combines **A + B**, with **C as an optional extra** for card payments. The name **Rupee Buddy** was picked to sound friendly rather than financial.

## 4. Designing the Mock-up
Five screens were designed (Home, Chat, Afford, Insights, Import). The LLM was used to review the design: checking that the numbers on each screen were consistent and that the wording was simple. Decisions such as putting a single number on the home screen and keeping bank messages on the device were my own.

## 5. Building and Testing the Prototype
The core feature (turning a chat message into expenses) was built with a local model (llama3.2:3b through Ollama) and tested on four realistic messages, in three versions:

| Version | Change | Result |
|---------|--------|--------|
| v1 | Basic prompt asking for JSON | Only the first expense in a message was captured (missed "bus back 80" and "tea and bun 150") |
| v2 | Rule that one message can hold several expenses, plus a worked example | All expenses captured, but the model invented a Rs 100 expense from "amathaka una" ("I forgot") and put coffee under Food |
| v3 | Category rule, plus a code check that every amount must appear in the user's message | All 4 messages parsed correctly with no invented amounts |

## 6. How the LLM Was Used
- **Helpful for:** brainstorming user problems, comparing idea options, reviewing mock-up wording and suggesting prompt improvements.
- **Not trusted blindly:** suggestions were checked against real student experience, and the prototype's output is validated in code, because testing showed the model can invent data.
- **Main lesson:** an LLM is a good partner for speeding up ideas, but the decisions and the final checks have to stay with the human.