from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import MessagesState

from formats import eMailFormat, Sentiment, eMailParser, Reflection
_format=PydanticOutputParser(pydantic_object=Reflection)
_llm=ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
_reflection_prompt=ChatPromptTemplate.from_messages([
    ("system",'''You are a reflection agent. You give critique of the reponse provided by 
    human based on the following context: 
    user email subject: {email_subject}
    user email body: {email_body}
    user sentiment: {email_sentiment}
    user urgency: {email_urgency}
    user category: {email_category}
    
    Output format should be: {format}'''),
    ("human", '''ai generated email subject: {response_email_subject}
    ai generated email body: {response_email_body}''')
]).partial(format=_format.get_format_instructions())

def reflection(big_state:MessagesState):
    state = big_state["messages"] if isinstance(big_state, dict) else big_state
    email: eMailFormat = state[-1].additional_kwargs["email"]
    sentiment: Sentiment = state[-1].additional_kwargs["sentiment"]
    category: str = state[-1].additional_kwargs["category"]
    response_email:eMailParser=state[-1].additional_kwargs["response_email"]

    user_email_subject = email.subject
    user_email_body = email.body
    user_email_sentiment = sentiment.sentiment
    user_email_urgency = sentiment.urgency
    user_email_category = category

    response_email_subject=response_email.subject
    response_email_body=response_email.body

    chain=_reflection_prompt|_llm|_format

    response:Reflection=chain.invoke({"email_subject":user_email_subject,"email_body":user_email_body,
        "email_sentiment":user_email_sentiment,"email_urgency":user_email_urgency,
    "email_category":user_email_category,"response_email_subject":response_email_subject,"response_email_body":response_email_body})
    new_additional_kwargs = state[-1].additional_kwargs.copy()
    new_additional_kwargs["reflection_context"] = response
    ai_response = AIMessage(content=f"Subject: {response.critique} Body:{response.superflows}",
                            additional_kwargs=new_additional_kwargs)
    return  {"messages": [ai_response]}