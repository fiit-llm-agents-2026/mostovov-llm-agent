from typing import Annotated
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import RemoveMessage, SystemMessage

class AgentState(MessagesState):
    summary: str

RULES = "Ты полезный ассистент. Если диалог длинный, используй сводку для контекста."