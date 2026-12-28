import os
import streamlit as st
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from ddgs import DDGS

# ---------- 1. Free DuckDuckGo Search Tool ----------
@tool("DuckDuckGo Search")
def search_tool(query: str) -> str:
    """Search the web for latest information on a topic."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No results found."
        output = []
        for r in results:
            output.append(f"Title: {r['title']}\nLink: {r['href']}\nSummary: {r['body']}\n")
        return "\n".join(output)
    except Exception as e:
        return f"Search failed: {e}"

# ---------- 2. Research Function ----------
def run_research(topic: str, api_key: str) -> str:
    # Groq LLM connection
    llm = LLM(
        model="openai/openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
    )

    # Single Agent
    researcher = Agent(
        role="Senior Research Analyst",
        goal=f"Research the topic '{topic}' and write a clear, factual report",
        backstory="You are an expert researcher. You always search the web first, "
                  "check facts, and write reports in simple English with sources.",
        tools=[search_tool],
        llm=llm,
        verbose=True,
        max_iter=5,
        allow_delegation=False,
    )

    # Single Task
    task = Task(
        description=(
            f"Research this topic: {topic}\n\n"
            "1. Use the DuckDuckGo Search tool at least 2 times with different queries.\n"
            "2. Then write a report with these headings:\n"
            "   # Title\n"
            "   ## Introduction\n"
            "   ## Key Points\n"
            "   ## Detailed Explanation\n"
            "   ## Conclusion\n"
            "   ## Sources (list the links you found)\n"
            "Write in simple, clear English. Do not invent facts or links."
        ),
        expected_output="A complete research report in Markdown with headings and source links.",
        agent=researcher,
    )

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)

# ---------- 3. Streamlit UI ----------
st.set_page_config(page_title="AI Research Agent", page_icon="🔍")
st.title("🔍 AI Research Agent")
st.write("Enter a topic. The agent will search DuckDuckGo and write a report using Groq.")

# Get API key from Streamlit Secrets, else ask user
api_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
if not api_key:
    api_key = st.text_input("Enter your Groq API Key", type="password")

topic = st.text_input("Research Topic", placeholder="e.g. Future of AI in Pakistan")

if st.button("Generate Report", type="primary"):
    if not api_key:
        st.error("Please add GROQ_API_KEY in Streamlit Secrets.")
    elif not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Agent is searching and writing... This can take 1-2 minutes."):
            try:
                report = run_research(topic.strip(), api_key)
                st.success("Report ready!")
                st.markdown(report)
                st.download_button(
                    "Download Report (.md)",
                    data=report,
                    file_name="research_report.md",
                    mime="text/markdown",
                )
            except Exception as e:
                st.error(f"Error: {e}")
