from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import MessageGraph, MessagesState

from formats import eMailFormat

_category_prompt=ChatPromptTemplate.from_messages([
    ("system","""You are a category classifier assistant. Analize and determine which
    deperetment the email belongs to among these depertments [billing, technical, genera].
    just return one word which is the name of the depertment"""),
    ("human","{email_body}")
])
_llm=ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
def category_classifier(big_state:MessagesState):
    state = big_state["messages"] if isinstance(big_state, dict) else big_state
    email: eMailFormat = state[-1].additional_kwargs["email"]
    updated_additional_kwargs=state[-1].additional_kwargs.copy()
    formated_email = f"Subject: {email.subject} Body:{email.body}"
    chain=_category_prompt|_llm
    response=chain.invoke({"email_body":formated_email})
    updated_additional_kwargs["category"]=response.content
    formated_response=AIMessage(content=response.content,additional_kwargs=updated_additional_kwargs)
    return   {"messages": [formated_response]}

if __name__=="__main__":
    email = eMailFormat("URGENT: Double charged on my credit card!!!", []
                        , [], '''This is ridiculous! I've been charged twice 
                for my subscription this month - once on the 5th for $49.99 
                and again on the 15th for the same amount. I want this fixed 
                immediately and a refund processed. I've been a loyal customer 
                for 3 years and this is unacceptable. My account number is AC12345.''')

    email_json = {"email": email}
    message = HumanMessage(content='', additional_kwargs=email_json)
    response=category_classifier([message])
    print(response)