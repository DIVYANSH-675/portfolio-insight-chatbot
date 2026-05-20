"""
Financial Chatbot API
======================
A simple REST API for the financial data chatbot.

Run: python api.py
Test: curl -X POST http://localhost:5000/chat -H "Content-Type: application/json" -d '{"question": "How many holdings does Garfield have?"}'
"""

from flask import Flask, request, jsonify
import pandas as pd
import difflib
import subprocess
import json
import re
import os
from typing import Optional, Dict
from enum import Enum

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)

# ============================================================
# Data Loading
# ============================================================

def load_data():
    """Load and preprocess the CSV files."""
    holdings = pd.read_csv('holdings.csv')
    trades = pd.read_csv('trades.csv')
    
    # Clean dates
    for col in ['AsOfDate', 'OpenDate', 'CloseDate']:
        if col in holdings.columns:
            holdings[col] = pd.to_datetime(holdings[col], format='%m/%d/%y', errors='coerce')
    
    # Clean numeric columns
    for col in ['PL_YTD', 'PL_MTD', 'PL_QTD', 'MV_Base', 'MV_Local', 'Qty', 'Price']:
        if col in holdings.columns:
            holdings[col] = pd.to_numeric(holdings[col], errors='coerce')
    
    for col in ['Quantity', 'Price', 'Principal', 'TotalCash']:
        if col in trades.columns:
            trades[col] = pd.to_numeric(trades[col], errors='coerce')
    
    if 'AsOfDate' in holdings.columns:
        holdings['Year'] = holdings['AsOfDate'].dt.year
    
    return holdings, trades

# ============================================================
# Query Types
# ============================================================

class QueryType(Enum):
    HOLDINGS_COUNT = "holdings_count"
    TRADES_COUNT = "trades_count"
    TOP_PERFORMERS = "top_performers"
    FUND_DETAILS = "fund_details"
    LIST_FUNDS = "list_funds"
    UNKNOWN = "unknown"

# ============================================================
# Data Tools
# ============================================================

class DataTools:
    def __init__(self, holdings: pd.DataFrame, trades: pd.DataFrame):
        self.holdings = holdings
        self.trades = trades
        h_funds = holdings['PortfolioName'].dropna().unique().tolist()
        t_funds = trades['PortfolioName'].dropna().unique().tolist()
        self.all_funds = sorted(set(h_funds + t_funds))
        self.fund_lookup = {f.lower(): f for f in self.all_funds}
    
    def find_fund(self, name: str) -> Optional[str]:
        clean = name.lower().strip()
        if clean in self.fund_lookup:
            return self.fund_lookup[clean]
        matches = difflib.get_close_matches(clean, self.fund_lookup.keys(), n=1, cutoff=0.6)
        return self.fund_lookup[matches[0]] if matches else None
    
    def get_holdings_count(self, fund: str) -> Dict:
        actual = self.find_fund(fund)
        if not actual:
            return {"error": f"Fund '{fund}' not found"}
        return {"fund": actual, "holdings": len(self.holdings[self.holdings['PortfolioName'] == actual])}
    
    def get_trades_count(self, fund: str) -> Dict:
        actual = self.find_fund(fund)
        if not actual:
            return {"error": f"Fund '{fund}' not found"}
        return {"fund": actual, "trades": len(self.trades[self.trades['PortfolioName'] == actual])}
    
    def get_top_performers(self, year: Optional[int] = None, top_n: int = 5) -> Dict:
        df = self.holdings.copy()
        if year and 'Year' in df.columns:
            df = df[df['Year'] == year]
        if df.empty:
            return {"error": "No data"}
        perf = df.groupby('PortfolioName')['PL_YTD'].sum().sort_values(ascending=False).head(top_n)
        return {"top_funds": [{"rank": i+1, "fund": n, "pl_ytd": float(v)} for i, (n, v) in enumerate(perf.items())]}
    
    def get_fund_details(self, fund: str) -> Dict:
        actual = self.find_fund(fund)
        if not actual:
            return {"error": f"Fund '{fund}' not found"}
        h = self.holdings[self.holdings['PortfolioName'] == actual]
        t = self.trades[self.trades['PortfolioName'] == actual]
        return {
            "fund": actual,
            "holdings": len(h),
            "trades": len(t),
            "pl_ytd": float(h['PL_YTD'].sum()) if 'PL_YTD' in h.columns else 0,
            "market_value": float(h['MV_Base'].sum()) if 'MV_Base' in h.columns else 0
        }
    
    def list_funds(self) -> Dict:
        return {"funds": self.all_funds, "count": len(self.all_funds)}

# ============================================================
# Question Parser
# ============================================================

class QuestionParser:
    PATTERNS = {
        QueryType.HOLDINGS_COUNT: ['holdings', 'positions'],
        QueryType.TRADES_COUNT: ['trades', 'transactions'],
        QueryType.TOP_PERFORMERS: ['best', 'top', 'performed', 'profit', 'highest'],
        QueryType.FUND_DETAILS: ['about', 'tell me', 'details', 'summary'],
        QueryType.LIST_FUNDS: ['list', 'all funds', 'what funds']
    }
    OUT_OF_SCOPE = ['weather', 'stock price', 'crypto', 'predict', 'news']
    
    @classmethod
    def parse(cls, q: str) -> QueryType:
        q = q.lower()
        for word in cls.OUT_OF_SCOPE:
            if word in q:
                return QueryType.UNKNOWN
        for qtype, keywords in cls.PATTERNS.items():
            for kw in keywords:
                if kw in q:
                    return qtype
        return QueryType.UNKNOWN
    
    @classmethod
    def find_fund(cls, q: str, tools: DataTools) -> Optional[str]:
        for fund in tools.all_funds:
            if fund.lower() in q.lower():
                return fund
        for word in re.findall(r'\b[a-zA-Z]+\b', q):
            if len(word) > 2:
                match = tools.find_fund(word)
                if match:
                    return match
        return None
    
    @classmethod
    def find_year(cls, q: str) -> Optional[int]:
        m = re.search(r'\b(20\d{2})\b', q)
        return int(m.group(1)) if m else None

# ============================================================
# AI Provider
# ============================================================

class LocalAI:
    def __init__(self, model: str = None):
        if model is None:
            model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
        self.model = model
    
    def respond(self, prompt: str) -> str:
        try:
            r = subprocess.run(
                ['ollama', 'run', self.model, prompt + " /no_think"],
                capture_output=True, text=True, timeout=60
            )
            return r.stdout.strip() or "Sorry can not find the answer"
        except:
            return "Sorry can not find the answer"

# OpenAI provider (optional)
try:
    import openai
    
    class CloudAI:
        def __init__(self, api_key: str, model: str = None):
            if model is None:
                model = os.getenv("OPENAI_MODEL", "gpt-4o")
            self.client = openai.OpenAI(api_key=api_key)
            self.model = model
        
        def respond(self, prompt: str) -> str:
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                return r.choices[0].message.content.strip()
            except:
                return "Sorry can not find the answer"
except ImportError:
    CloudAI = None

# ============================================================
# Chatbot
# ============================================================

PROMPT = """You're a helpful financial analyst. Answer based ONLY on this data:
{data}

Question: {question}

Rules: Be concise. Format numbers with commas. If data doesn't have the answer, say exactly: "Sorry can not find the answer"
Answer:"""

class FinancialChatbot:
    def __init__(self, holdings, trades, use_openai=False, api_key=None):
        self.tools = DataTools(holdings, trades)
        if use_openai and api_key and CloudAI:
            self.brain = CloudAI(api_key)
        else:
            self.brain = LocalAI()
    
    def chat(self, question: str) -> dict:
        qtype = QuestionParser.parse(question)
        
        if qtype == QueryType.UNKNOWN:
            return {
                "question": question,
                "answer": "Sorry can not find the answer",
                "thinking": "Question is out of scope"
            }
        
        data = self._get_data(qtype, question)
        if "error" in data:
            return {
                "question": question,
                "answer": "Sorry can not find the answer",
                "thinking": data.get("error", "Error"),
                "data": data
            }
        
        prompt = PROMPT.format(data=json.dumps(data, indent=2, default=str), question=question)
        response = self.brain.respond(prompt)
        
        return {
            "question": question,
            "answer": response,
            "thinking": f"Query type: {qtype.value}",
            "data": data
        }
    
    def _get_data(self, qtype, question):
        if qtype == QueryType.HOLDINGS_COUNT:
            fund = QuestionParser.find_fund(question, self.tools)
            return self.tools.get_holdings_count(fund) if fund else {"error": "No fund specified"}
        elif qtype == QueryType.TRADES_COUNT:
            fund = QuestionParser.find_fund(question, self.tools)
            return self.tools.get_trades_count(fund) if fund else {"error": "No fund specified"}
        elif qtype == QueryType.TOP_PERFORMERS:
            year = QuestionParser.find_year(question)
            return self.tools.get_top_performers(year)
        elif qtype == QueryType.FUND_DETAILS:
            fund = QuestionParser.find_fund(question, self.tools)
            return self.tools.get_fund_details(fund) if fund else {"error": "No fund specified"}
        elif qtype == QueryType.LIST_FUNDS:
            return self.tools.list_funds()
        return {"error": "Unknown query type"}

# ============================================================
# API Endpoints
# ============================================================

# Initialize
holdings_df, trades_df = load_data()
use_openai = os.getenv("AI_BACKEND", "").lower() == "openai"
chatbot = FinancialChatbot(
    holdings_df,
    trades_df,
    use_openai=use_openai,
    api_key=os.getenv("OPENAI_API_KEY")
)

@app.route('/')
def index():
    """API info."""
    return jsonify({
        "name": "Financial Chatbot API",
        "version": "1.0",
        "endpoints": {
            "POST /chat": "Ask a question",
            "GET /funds": "List all funds",
            "GET /fund/<name>": "Get fund details",
            "GET /health": "Health check"
        }
    })

@app.route('/health')
def health():
    """Health check."""
    return jsonify({"status": "ok"})

@app.route('/chat', methods=['POST'])
def chat():
    """Ask a question to the chatbot."""
    data = request.get_json(silent=True) or {}
    question = data.get('question', '')
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    result = chatbot.chat(question)
    return jsonify(result)

@app.route('/funds')
def funds():
    """List all funds."""
    return jsonify(chatbot.tools.list_funds())

@app.route('/fund/<name>')
def fund_details(name):
    """Get details for a specific fund."""
    return jsonify(chatbot.tools.get_fund_details(name))

@app.route('/top_performers')
def top_performers():
    """Get top performing funds."""
    year = request.args.get('year', type=int)
    top_n = request.args.get('top_n', default=5, type=int)
    return jsonify(chatbot.tools.get_top_performers(year, top_n))

# ============================================================
# Run
# ============================================================

if __name__ == '__main__':
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    print("\n" + "="*50)
    print("🏦 Financial Chatbot API")
    print("="*50)
    print(f"📊 Loaded {len(holdings_df):,} holdings, {len(trades_df):,} trades")
    print(f"🎯 {len(chatbot.tools.all_funds)} funds available")
    print("\nEndpoints:")
    print("  POST /chat         - Ask a question")
    print("  GET  /funds        - List all funds")
    print("  GET  /fund/<name>  - Fund details")
    print("  GET  /top_performers - Top performers")
    print("  GET  /health       - Health check")
    print("\n" + "="*50)
    
    app.run(host=host, port=port, debug=debug)
