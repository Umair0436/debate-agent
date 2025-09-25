from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

class State(TypedDict):
    messages: Annotated[list, add_messages]
    topic: str
    for_output: str
    against_output: str
    analysis_output: str

def for_node(state: State):
    topic = state["topic"]
    prompt = f"""
    You are participating in a debate.
    Your role: Support the motion (FOR).
    Topic: "{topic}"

    Give exactly one short, clear, and logical argument in favor of this topic.
    Limit your response strictly between 50 and 70 words. Do not exceed this limit.
    """
    response = llm.invoke(prompt)
    return {"for_output": response.content}

def against_node(state: State):
    topic = state["topic"]
    for_argument = state["for_output"]
    prompt = f"""
    You are participating in a debate.
    Your role: Oppose the motion (AGAINST).
    Topic: "{topic}"

    Reply directly to this FOR side argument: "{for_argument}"
    Give exactly one short, clear, and logical counterargument.
    Limit your response strictly between 50 and 70 words. Do not exceed this limit.
    """
    response = llm.invoke(prompt)
    return {"against_output": response.content}

def analysis_node(state: State):
    for_argument = state["for_output"]
    against_argument = state["against_output"]
    prompt = f"""
    You are a neutral judge.
    Summarize this round briefly in a balanced way.
    FOR side said: {for_argument}
    AGAINST side said: {against_argument}

    Write your summary strictly between 50 and 70 words. Do not exceed this limit.
    """
    response = llm.invoke(prompt)
    return {"analysis_output": response.content}

graph_builder = StateGraph(State)

graph_builder.add_node("for_node", for_node)
graph_builder.add_node("against_node", against_node)
graph_builder.add_node("analysis_node", analysis_node)

graph_builder.add_edge(START, "for_node")
graph_builder.add_edge("for_node", "against_node")
graph_builder.add_edge("against_node", "analysis_node")
graph_builder.add_edge("analysis_node", END)

graph = graph_builder.compile()

user_input = input("Enter debate topic: ")

rounds = 3
context = []

for current_round in range(1, rounds+1):
    state = {"messages": [], "topic": user_input, "for_output": "", "against_output": "", "analysis_output": "", "context": context}
    
    for_result = for_node(state)
    state.update(for_result)

    against_result = against_node(state)
    state.update(against_result)

    analysis_result = analysis_node(state)
    state.update(analysis_result)

    context.append({
        "for": state["for_output"],
        "against": state["against_output"],
        "summary": state["analysis_output"]
    })

    print(f"\n--- Round {current_round} Results ---")
    print("FOR:", state["for_output"])
    print("AGAINST:", state["against_output"])
    print("ANALYSIS:", state["analysis_output"])
    print("------------------------------\n")



