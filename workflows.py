from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from retrieval import retrieve_research

# Initialize LLM
llm = ChatOpenAI(model_name="gpt-4", temperature=0)

# Prompt templates
summarize_prompt = PromptTemplate(
    input_variables=["papers"],
    template="Summarize the following research papers for a literature review:\n{papers}"
)
citation_prompt = PromptTemplate(
    input_variables=["papers"],
    template="Verify citations from these research papers and return in standard format:\n{papers}"
)

# Chains
summarize_chain = LLMChain(llm=llm, prompt=summarize_prompt)
citation_chain = LLMChain(llm=llm, prompt=citation_prompt)

# Workflow with LangGraph
def build_research_workflow():
    graph = StateGraph()

    def search_node(state):
        query = state["query"]
        papers = retrieve_research(query)
        state["papers"] = papers
        return state

    def summarize_node(state):
        summaries = summarize_chain.run(papers=state["papers"])
        state["summaries"] = summaries
        return state

    def citation_node(state):
        citations = citation_chain.run(papers=state["papers"])
        state["citations"] = citations
        return state

    graph.add_node("search", search_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("citation", citation_node)

    graph.set_entry_point("search")
    graph.add_edge("search", "summarize")
    graph.add_edge("summarize", "citation")
    graph.add_edge("citation", END)

    return graph

if __name__ == "__main__":
    workflow = build_research_workflow()
    state = workflow.run({"query": "AI in molecular chemistry"})
    print("Summaries:", state["summaries"])
    print("Citations:", state["citations"])
