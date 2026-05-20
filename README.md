# Portfolio Insight Chatbot

Portfolio Insight Chatbot is a small Flask API and notebook workspace for asking natural-language questions about portfolio holdings and trade data. It loads local CSV files, extracts fund-level facts, and can optionally use Ollama or OpenAI to turn structured results into concise analyst-style answers.

## Features

- REST API for holdings, trades, funds, and top performers.
- Rule-based question routing for common portfolio questions.
- Local CSV-backed data analysis using pandas.
- Optional local LLM responses through Ollama.
- Optional OpenAI responses through `OPENAI_API_KEY`.
- Jupyter notebooks for exploration and executed examples.

## Project Structure

```text
.
├── api.py                         # Flask API and chatbot logic
├── holdings.csv                   # Holdings dataset
├── trades.csv                     # Trades dataset
├── financial_chatbot.ipynb        # Main notebook
├── financial_chatbot_executed.ipynb
├── chatbot.ipynb
├── chatbot_solution.ipynb
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

For local LLM responses, install Ollama and pull the default model:

```bash
ollama pull qwen3:8b
```

To use OpenAI instead, set `OPENAI_API_KEY` in `.env` and set `AI_BACKEND=openai`.

## Run

```bash
python api.py
```

The API starts on `http://localhost:5000` by default.

## API Endpoints

```bash
curl http://localhost:5000/health
curl http://localhost:5000/funds
curl "http://localhost:5000/top_performers?top_n=5"
curl http://localhost:5000/fund/Garfield
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"How many holdings does Garfield have?"}'
```

## Example Questions

- How many holdings does Garfield have?
- How many trades does HoldCo 1 have?
- Which funds performed best in 2023?
- Tell me about Garfield.
- List all funds.

## Data

The repository includes sample `holdings.csv` and `trades.csv` files used by the API and notebooks. Do not commit private client, portfolio, or production data without reviewing it first.

## Validation

```bash
python -m py_compile api.py
```

You can also import the Flask app in tests and exercise endpoints through `app.test_client()`.
