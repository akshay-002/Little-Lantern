# Little Lantern

Little Lantern is a bedtime story generator for children ages 5 to 10. Python coordinates story generation with Claude Haiku 5.5, validates model responses, and publishes each story after editorial and age-suitability checks.

## Architecture

[Open the architecture diagram at full size](docs/little-lantern-architecture.png).

![Little Lantern architecture showing writer routing, judge and repair, final safety checks, and scoped edits](docs/little-lantern-architecture.png)

FastAPI coordinates the workflow, Pydantic validates inputs and structured responses, and React with TypeScript renders the app. All model roles use Claude Haiku 5.5 through the Anthropic Messages API.

- **Generate a story.** Python screens the request for contact details. Cozy chooses a specialist and drafts in one Claude call. A Mystery card starts from one of two hand-written clue sequences for its category. Claude writes the title and ending. Personalized sends the nickname and animal to the hero storyteller.
- **Review and publish.** The judge checks the draft and cites any issue. New Cozy and Personalized stories use one review for the premise and bedtime rubric. Card mysteries run clue and continuity checks in parallel. Each request reuses one Claude client across its stages. The writer gets up to two required repairs. A separate age-suitability check screens the final story and reviewer notes before publication.
- **Change one thing.** Python loads the approved version and limits the edit to two paragraphs or half the story rounded down, whichever is smaller. Cozy can switch writers for a mood change. The judge and safety check review the update. A failed edit leaves the original visible.
- **Read and inspect.** The browser handles narration and music. Reviewer view opens after approval and shows the workflow, evidence, latency, and token usage. The server keeps up to 80 approved versions in memory.

## Run it locally

You’ll need **Python 3.13**, **Node.js 24**, and an **Anthropic API key** with access to Claude Haiku 5.5. Run these commands in Windows PowerShell from the folder containing `main.py`.

### 1. Install and build

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

### 2. Add your Claude key

```powershell
if (!(Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

Open `.env` and paste your key after `ANTHROPIC_API_KEY=`. Git ignores this file.

### 3. Start the app

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app
```

Keep the terminal open and visit [localhost:8000](http://127.0.0.1:8000/). FastAPI serves the built frontend and API from the same port.

- If port 8000 is busy, append `--port 8001` to the start command and open [localhost:8001](http://127.0.0.1:8001/).
- If Claude rejects the key, check `.env` and restart Uvicorn. A key set in your shell takes precedence.
- After pulling an update, rebuild the frontend and restart Uvicorn so the page and API use the same version.

## What I’d try first

Flip a **Mystery with clues** card and open the story. In **Reviewer view**, follow a **Clue** link to where it first appears and a **Payoff** link to how it helps solve the mystery. The panel also shows the writer, draft, review, server time, and token usage.

Try **Change one thing** with “Add the line ‘What a lovely surprise!’ in the last paragraph.” If the edit fails review, the original stays visible.

Use made-up nicknames. Story ideas, nicknames, and edit requests are sent to Claude. The local [API docs](http://127.0.0.1:8000/docs) list endpoints and request formats.

## App screenshots

### Mystery with clues

Flip a card to reveal which kind of mystery you will solve.

![A revealed mystery card beside two face-down cards](docs/screenshots/03-mystery-card.png)

### Personalized story

Enter a nickname and pick an animal to become the hero.

![The nickname input and animal choices](docs/screenshots/05-personalized-setup.png)

### Reviewer View

See how the judge reviewed the story, how the clues pay off, and what the run used.

![The reviewer panel with editorial evidence and workflow details](docs/screenshots/08-reviewer-view.png)

## What I tested

I verified the Windows setup from a clean copy. The timings below measure the full wait until the story or edit is approved.

| Scenario | Approved | Average wait |
| --- | ---: | ---: |
| Cozy adventure | 2 of 2 | 10.5 s |
| Mystery with clues | 6 of 6 | 17.4 s |
| Personalized story | 2 of 2 | 9.8 s |
| Change one thing | 4 of 4 | 10.6 s |

Four of the six Mysteries needed one rewrite. The two that passed on the first draft opened in under 11 seconds. I’d next use human-labeled stories to measure when the judge misses a weak clue or requests an unnecessary repair.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix frontend test
```

The default tests make no paid API calls. The optional live safety checks are in [tests/test_guardrails.py](tests/test_guardrails.py).

**Start in the code** with [main.py](main.py) for the API, [story_engine.py](story_engine.py) for the planner and judge, and [frontend/src/main.tsx](frontend/src/main.tsx) for the reader and reviewer flows.
