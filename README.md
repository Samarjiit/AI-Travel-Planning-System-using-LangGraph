# AI Travel Planning System using LangGraph

A Real-World Multi-Agent AI System built using LangGraph. Four AI agents collaborate to automatically plan a complete trip — flights, hotels, itinerary, and a final consolidated response.

---

## Features

- Flight Search Agent
- Hotel Search Agent
- Itinerary Planning Agent
- Final Response Agent
- Memory using PostgreSQL
- Real-time API Integration
- Streamlit Web Interface

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Orchestration | LangGraph |
| Framework | LangChain |
| LLM Provider | Groq (Llama 3.3 70B) |
| Memory | PostgreSQL |
| UI | Streamlit |
| Search | Tavily API |
| Flights | AviationStack API |

---

## Setup

### Step 1 — Create Python Environment

```bash
python -m venv langgraph_env3
```

Activate it:

```bash
# Windows
langgraph_env3\Scripts\activate
```

### Step 2 — Install Dependencies

```bash
pip install langgraph langchain langchain-openai langchain-groq langchain-community \
    langchain-tavily psycopg[binary] psycopg_pool python-dotenv tavily-python \
    requests streamlit

pip install -U "psycopg[binary,pool]" langgraph-checkpoint-postgres
```

### Step 3 — Install PostgreSQL

Download and install from: https://www.postgresql.org/download/

> **Important:** Note the **password** and **port number** you set during installation — you will need them for the database connection string.

### Step 4 — Create Database

Open a PostgreSQL client and run:

```sql
CREATE DATABASE langgraph_memory_demo;
```

### Step 5 — Setup `.env` File

Create a `.env` file in the project root and add:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
DATABASE_URL=postgresql://postgres:postgres@localhost:5433/langgraph_memory_demo
```

### Step 6 — Get API Keys

| Service | URL |
|---------|-----|
| Groq | https://console.groq.com |
| Tavily | https://tavily.com |
| AviationStack | https://aviationstack.com |

---

## Running the Application

**Terminal (multi-agent system test):**

```bash
python main.py
```

**Streamlit Web App:**

```bash
streamlit run frontend.py
```

---

## Example Prompt

```
Plan a complete 7 days Japan trip including flights, hotels and sightseeing under 2 lakhs.
```

---

## Project Workflow

```
Flight Agent → searches available flights
Hotel Agent  → searches available hotels
Itinerary Agent → creates a day-by-day travel plan
Final Agent  → combines all results into one response
PostgreSQL   → stores conversation memory across sessions
```

---
