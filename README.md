# DevPilot AI

**A Local-First Autonomous Multi-Agent Platform for Full-Stack Application Generation**

DevPilot AI is an AI-powered development platform designed to automate the creation of full-stack applications through specialized AI agents. It uses a local Large Language Model (LLM) to analyze requirements, design software architecture, generate application code, and review generated components.

## Key Features

- **Requirement Analysis:** Transform natural-language descriptions into structured application requirements.
- **Architecture Design:** Generate application architectures using specialized AI agents.
- **Architecture Review:** Evaluate proposed architectures before code generation.
- **Frontend Generation:** Generate frontend application code.
- **Backend Generation:** Generate structured FastAPI backend projects.
- **Code Review:** Analyze generated code and identify potential issues.
- **Automated Workflow:** Orchestrate development stages using LangGraph.
- **Local LLM Integration:** Run AI inference locally through Ollama.

## Architecture

DevPilot AI follows a multi-agent architecture:

```text
User Requirements
       |
       v
Requirement Analyst
       |
       v
Architecture Designer
       |
       v
Architecture Reviewer
       |
       v
Human Approval
       |
       v
Frontend Developer
       |
       v
Frontend Reviewer
       |
       v
Backend Developer
       |
       v
Backend Reviewer
       |
       v
Project Writer
       |
       v
Generated Application
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| AI Orchestration | LangGraph |
| LLM Integration | Ollama |
| Local Language Model | Qwen 2.5 |
| Database | SQLite, SQLAlchemy |
| Data Validation | Pydantic |
| Testing | Pytest |

## Project Structure

```text
devpilot-ai/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── api/
│   │   ├── core/
│   │   ├── database/
│   │   ├── execution/
│   │   ├── graph/
│   │   ├── llm/
│   │   ├── schemas/
│   │   └── services/
│   ├── tests/
│   ├── generated_backend_preview/
│   ├── requirements.txt
│   └── pytest.ini
├── .gitignore
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.11+
- Ollama
- Git

### Installation

Clone the repository:

```bash
git clone https://github.com/hechem1234/devpilot-ai.git
cd devpilot-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables using the provided example:

```bash
cp backend/.env.example backend/.env
```

Configure Ollama and the required model in your environment settings.

### Running the Backend

```bash
cd backend
uvicorn app.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Project Status

DevPilot AI is actively under development. Features and architecture are progressively implemented and tested.

## Author

Developed as a personal engineering project focused on Artificial Intelligence, Large Language Models, and Multi-Agent Systems.
