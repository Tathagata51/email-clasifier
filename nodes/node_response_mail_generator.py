from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from formats import eMailFormat, Sentiment, eMailParser, Reflection
from nodes.node_category_classifier import category_classifier
from nodes.node_content_analyzer import content_analyzer
from nodes.node_reflection import reflection
from langgraph.graph import MessageGraph, MessagesState
#("system","addtional context: {reflection_context}"),
prompt_text=[
    ("system",'''You are an email generator assistant, generate an response email based
    on the information from the user. The response should follow the following structure:
    {format}.
    '''),
    MessagesPlaceholder(variable_name="additional_context"),
    ("human",'''user email subject: {email_subject}
    user email body: {email_body}
    user sentiment: {email_sentiment}
    user urgency: {email_urgency}
    user category: {email_category}''')
]
_mail_parser=PydanticOutputParser(pydantic_object=eMailParser)
mail_generator_prompt=ChatPromptTemplate.from_messages(prompt_text)
_llm=ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
def generate_response_generator(big_state:MessagesState):
    state = big_state["messages"] if isinstance(big_state, dict) else big_state
    email:eMailFormat=state[-1].additional_kwargs["email"]
    sentiment:Sentiment=state[-1].additional_kwargs["sentiment"]
    category:str = state[-1].additional_kwargs["category"]
    final_prompt=None
    try:
        context:Reflection = state[-1].additional_kwargs["reflection_context"]
        ai_mail:eMailParser = state[-1].additional_kwargs["response_email"]
        extra=[
            ("system",f'''Previous AI generated Response mail details:
            1. subject:{ai_mail.subject}
            2. body: {ai_mail.body}
            Critcisim on the ai generated mail for improvement:
            1. critique {context.critique}
            2. superflows {context.superflows}
            ''')
        ]
        final_prompt=mail_generator_prompt.partial(format=_mail_parser.get_format_instructions(),additional_context=extra)
    except:
        final_prompt=mail_generator_prompt.partial(format=_mail_parser.get_format_instructions(),additional_context=[])

    email_subject=email.subject
    email_body=email.body
    email_sentiment=sentiment.sentiment
    email_urgency=sentiment.urgency
    email_category=category

    chain=final_prompt|_llm|_mail_parser
    response:eMailParser=chain.invoke({"email_subject":email_subject,"email_body":email_body,
        "email_sentiment":email_sentiment,"email_urgency":email_urgency,
    "email_category":email_category})
    new_additional_kwargs=state[-1].additional_kwargs.copy()
    new_additional_kwargs["response_email"]=response
    ai_response=AIMessage(content=f"Subject: {response.subject} Body:{response.body}",additional_kwargs=new_additional_kwargs)
    return   {"messages": [ai_response]}

if __name__=="__main__":
    email = eMailFormat("URGENT: Double charged on my credit card!!!", []
                        , [], '''This is ridiculous! I've been charged twice 
                for my subscription this month - once on the 5th for $49.99 
                and again on the 15th for the same amount. I want this fixed 
                immediately and a refund processed. I've been a loyal customer 
                for 3 years and this is unacceptable. My account number is AC12345.''')

    optional_args = {"email": email,"reflection_context":[]}
    message = HumanMessage(content='', additional_kwargs=optional_args)
    state=[message]
    response = content_analyzer(state)
    state.append(response)
    response = category_classifier(state)
    state.append(response)
    response=generate_response_generator(state)
    state.append(response)
    response=reflection(state)
    state.append(response)
    response = generate_response_generator(state)
    state.append(response)
    print("****FULL RESPONSE****")
    for s in state:
        print(s)
    print("****FINAL RESPONSE****")
    print(state[-1])



