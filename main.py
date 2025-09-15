from langchain_core.messages import HumanMessage
from langgraph.constants import END
from langgraph.graph import MessageGraph, MessagesState, StateGraph

from formats import eMailFormat
from nodes.node_category_classifier import category_classifier
from nodes.node_content_analyzer import content_analyzer
from nodes.node_reflection import reflection
from nodes.node_response_mail_generator import generate_response_generator

graph=StateGraph(MessagesState)
def do_reflect(state:MessagesState):
    messages = state["messages"] if isinstance(state, dict) else state
    reflcetion_count=len(messages)-4
    if reflcetion_count>5:
        return END
    return "reflection"
graph.add_node("sentiment",content_analyzer)
graph.add_node("category",category_classifier)
graph.add_node("generate",generate_response_generator)
graph.add_node("reflection",reflection)
graph.set_entry_point("sentiment")

graph.add_edge("sentiment","category")
graph.add_edge("category","generate")
graph.add_edge("reflection","generate")
graph.add_conditional_edges("generate",do_reflect,{"reflection":"reflection",END:END})

app=graph.compile()
if __name__ == '__main__':
    print("Hi")
    email = eMailFormat("URGENT: Double charged on my credit card!!!", []
                        , [], '''This is ridiculous! I've been charged twice 
                    for my subscription this month - once on the 5th for $49.99 
                    and again on the 15th for the same amount. I want this fixed 
                    immediately and a refund processed. I've been a loyal customer 
                    for 3 years and this is unacceptable. My account number is AC12345.''')

    optional_args = {"email": email, "reflection_context": []}
    initial_message=HumanMessage(content='', additional_kwargs=optional_args)
    response=app.invoke({"messages":[initial_message]})
    print(response['messages'][-1].content)
