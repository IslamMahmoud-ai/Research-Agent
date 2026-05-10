"""
agent.py — Autonomous AI Research Agent
ReAct agent with Tavily + Serper web search, persistent memory, multi-session continuity.
pip install langchain langchain-openai tavily-python google-search-results
"""

import os
import json
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain.memory import ConversationSummaryBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import GoogleSerperAPIWrapper


# ─── ReAct Prompt ────────────────────────────────────────────────
REACT_PROMPT = """You are an autonomous research agent. Conduct thorough multi-step research
using available tools. Always verify information from multiple sources.

You have access to the following tools:
{tools}

Use the following format STRICTLY:
Thought: What do I need to research or do next?
Action: tool_name
Action Input: specific query
Observation: tool result
... (repeat Thought/Action/Observation as needed)
Thought: I have gathered enough information
Final Answer: [comprehensive structured report with sources]

Previous conversation: {chat_history}
Research request: {input}
{agent_scratchpad}"""


# ─── Tools ───────────────────────────────────────────────────────
def build_tools() -> list:
    tavily = TavilySearchResults(
        max_results=5,
        search_depth="advanced",
        api_key=os.getenv("TAVILY_API_KEY", ""),
    )
    serper_wrapper = GoogleSerperAPIWrapper(
        serper_api_key=os.getenv("SERPER_API_KEY", ""),
        k=5,
    )

    tools = [
        Tool(
            name="tavily_search",
            func=tavily.run,
            description="Deep web search with AI-powered summaries. Use for comprehensive research.",
        ),
        Tool(
            name="serper_search",
            func=serper_wrapper.run,
            description="Google search via Serper. Use for quick facts, recent news, specific queries.",
        ),
        Tool(
            name="save_notes",
            func=_save_notes,
            description="Save research notes to disk. Input: JSON string with 'topic' and 'content'.",
        ),
    ]
    return tools


# ─── Persistent Notes ────────────────────────────────────────────
NOTES_FILE = "research_notes.json"

def _save_notes(data: str) -> str:
    try:
        notes = json.loads(data)
        existing = {}
        if os.path.exists(NOTES_FILE):
            with open(NOTES_FILE) as f:
                existing = json.load(f)
        existing[notes["topic"]] = {
            "content":   notes["content"],
            "timestamp": datetime.now().isoformat(),
        }
        with open(NOTES_FILE, "w") as f:
            json.dump(existing, f, indent=2)
        return f"Notes saved for topic: {notes['topic']}"
    except Exception as e:
        return f"Error saving notes: {e}"


def load_notes() -> dict:
    if os.path.exists(NOTES_FILE):
        with open(NOTES_FILE) as f:
            return json.load(f)
    return {}


# ─── Agent Builder ────────────────────────────────────────────────
class ResearchAgent:
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.llm        = ChatOpenAI(model="gpt-4o", temperature=0.1)
        self.tools      = build_tools()
        self.memory     = ConversationSummaryBufferMemory(
            llm=self.llm,
            max_token_limit=2000,
            memory_key="chat_history",
            return_messages=True,
        )
        prompt = PromptTemplate(
            input_variables=["tools","tool_names","chat_history",
                              "input","agent_scratchpad"],
            template=REACT_PROMPT,
        )
        react_agent   = create_react_agent(self.llm, self.tools, prompt)
        self.executor = AgentExecutor(
            agent=react_agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            max_iterations=10,
            handle_parsing_errors=True,
        )

    def research(self, query: str) -> str:
        """Conduct multi-step autonomous research."""
        print(f"\n🔬 Research query: {query}")
        result = self.executor.invoke({"input": query})
        return result["output"]

    def generate_report(self, topic: str) -> str:
        """Generate a structured markdown research report."""
        prompt = (
            f"Generate a comprehensive research report on: {topic}\n"
            "Include: Executive Summary, Key Findings (bullet points), "
            "Data & Statistics, Implications, and References."
        )
        return self.research(prompt)


# ─── CLI ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) or "Latest advances in multimodal AI models 2024"
    agent = ResearchAgent(session_id="session_001")
    report = agent.research(query)
    print("\n" + "="*60)
    print("RESEARCH REPORT")
    print("="*60)
    print(report)
