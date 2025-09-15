from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticToolsParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from formats import eMailFormat,Sentiment
from langgraph.graph import MessagesState
import json

_llm=ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
_sentiment_parser=PydanticOutputParser(pydantic_object=Sentiment)
_analyzer_prompt=ChatPromptTemplate.from_messages([
    ("system",'''You are an sentiment analyzer assistant, extract sentiment and
    urgency from the email body provided by human and give the output 
    in following format {format}'''),
    ("human","{email_body}")
]).partial(format=_sentiment_parser.get_format_instructions())

def content_analyzer(big_state:MessagesState):
    state = big_state["messages"] if isinstance(big_state, dict) else big_state
    email:eMailFormat=state[-1].additional_kwargs["email"]
    formated_email=f"Subject: {email.subject} Body:{email.body}"
    chain=_analyzer_prompt|_llm|_sentiment_parser
    response=chain.invoke({"email_body":formated_email})
    if isinstance(response,Sentiment):
        formatted_response=f"Sentiment: {response.sentiment}, Urgency: {response.urgency}"
    else: formatted_response=str(response)
    new_kwars=state[-1].additional_kwargs.copy()
    new_kwars["sentiment"]=response
    formatted_ai_response=AIMessage(content=f"{formatted_response}",additional_kwargs=new_kwars)
    return   {"messages": [formatted_ai_response]}

if __name__=="__main__":
    email=eMailFormat("URGENT: Double charged on my credit card!!!",[]
            ,[],'''This is ridiculous! I've been charged twice 
            for my subscription this month - once on the 5th for $49.99 
            and again on the 15th for the same amount. I want this fixed 
            immediately and a refund processed. I've been a loyal customer 
            for 3 years and this is unacceptable. My account number is AC12345.''')

    email_json = {"email":email}
    message=HumanMessage(content='',additional_kwargs=email_json)
    response=content_analyzer([message])
    print(response.content)
    email:eMailFormat=response.additional_kwargs["email"]
    sn:Sentiment=response.additional_kwargs["sentiment"]
    formated_email = f"Subject: {email.subject} Body:{email.body}"
    print(formated_email)
    sentiment=f"Sentiment: {sn.sentiment}, Urgency: {sn.urgency}"
    print(sentiment)

