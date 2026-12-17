<div align="center">

<img src="assets/hero.svg" alt="Agentic AI with LangGraph" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)

**A hands-on journey from a two-node graph to tool-using, remembering, human-approved AI agents.**

[Learning path](#-learning-path) · [Workflow patterns](#-workflow-patterns) · [Chatbot](#-the-chatbot) · [Quick start](#-quick-start)

</div>

---

## 🧭 Learning path

<img src="assets/path.svg" alt="Eight-step learning path" width="100%">

| # | Module | What you'll build |
|:-:|---|---|
| 01 | [Sequential Workflows](Sequential%20Workflows) | BMI calculator, LLM Q&A, prompt chaining for blogs |
| 02 | [Parallel Workflows](Parallel%20Workflows) | Batsman stats, UPSC essay evaluator |
| 03 | [Conditional Workflows](Conditional%20Workflows) | Quadratic equation solver, sentiment-based review replies |
| 04 | [Iterative Workflows](Interative%20Workflows) | X post generator that critiques and improves itself |
| 05 | [Chatbot](Chatbot%20using%20Langgraph) | A basic chatbot with conversation memory |
| 06 | [Persistence](Persistence%20in%20LangGraph) | Checkpoints and saved graph state |
| 07 | [Memory in LLMs](Memory%20in%20LLM) | Short-term memory: Postgres persistence, trimming, deletion, summarization |
| 08 | [LangSmith Masterclass](Langsmith-Masterclass) | Tracing LLM calls, chains, RAG (v1 → v4), agents and graphs |

**Then go further:** [Subgraphs, tools, MCP, RAG and human-in-the-loop](Langgraph%20-%20Chatbot)

## 🔀 Workflow patterns

<table>
<tr><th>⚡ Parallel</th><th>🔁 Iterative</th></tr>
<tr><td>

```mermaid
flowchart TD
    S([START]) --> L[Language]
    S --> A[Analysis]
    S --> T[Thought]
    L --> F[Final evaluation]
    A --> F
    T --> F
    F --> E([END])
```

</td><td>

```mermaid
flowchart TD
    S([START]) --> G[Generate post]
    G --> V{Evaluate}
    V -- approved --> E([END])
    V -- needs improvement --> O[Optimize]
    O --> V
```

</td></tr>
</table>

## 🤖 The chatbot

<img src="assets/stack.svg" alt="Chatbot architecture layers" width="100%">

| Capability | File |
|---|---|
| Basic graph | [`langgraph_backend.py`](Langgraph%20-%20Chatbot/langgraph_backend.py) |
| SQLite memory | [`langgraph_database_backend.py`](Langgraph%20-%20Chatbot/langgraph_database_backend.py) |
| Web search, calculator, stock price | [`langgraph_tool_backend.py`](Langgraph%20-%20Chatbot/langgraph_tool_backend.py) |
| Model Context Protocol (MCP) | [`langgraph_mcp_backend.py`](Langgraph%20-%20Chatbot/langgraph_mcp_backend.py) |
| Chat with your PDF (RAG) | [`langgraph_rag_backend.py`](Langgraph%20-%20Chatbot/langgraph_rag_backend.py) |
| 🙋 Human approval before buying stock | [`chatbot_with_hitl.py`](Langgraph%20-%20Chatbot/chatbot_with_hitl.py) |
| Subgraphs | [`Subgraph.ipynb`](Langgraph%20-%20Chatbot/Subgraph.ipynb) · [`Subgraph_Shared.ipynb`](Langgraph%20-%20Chatbot/Subgraph_Shared.ipynb) |

## 🚀 Quick start

```bash
git clone https://github.com/itskunalkumar/Agentic-AI-Langgraph.git
cd Agentic-AI-Langgraph

python -m venv ai-env
source ai-env/bin/activate        # Windows: ai-env\Scripts\activate

pip install -r requirements.txt
pip install faiss-cpu pypdf aiosqlite requests langchain-mcp-adapters \
            langgraph-checkpoint-postgres "psycopg[binary]" duckduckgo-search ipykernel
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key
GOOGLE_API_KEY=your_key
ALPHA_API_KEY=your_key      # stock prices (Alpha Vantage)
SERPER_API_KEY=your_key     # web search

# Optional: LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_key
```

Run the human-in-the-loop agent:

```bash
python "Langgraph - Chatbot/chatbot_with_hitl.py"
```

Or open any notebook and run it top to bottom.

<details>
<summary><b>🔧 Extra setup for some examples</b></summary>

<br>

| Example | Needs |
|---|---|
| X post generator | [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b` |
| PDF RAG chatbot | `ollama pull nomic-embed-text` |
| Memory persistence | A PostgreSQL server on `localhost:5432` |
| MCP chatbot | Your own MCP math server (update its path in the backend) |

</details>

> [!NOTE]
> The Streamlit front ends are work in progress and don't yet run from a fresh clone.

---

<div align="center">

### 👨‍💻 Kunal Kumar

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kunalbtech2024/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/itskunalkumar)

⭐ **If this helped you, star the repo!**

</div>
