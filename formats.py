from typing import TypedDict, List
from pydantic import BaseModel,Field


class eMailFormat():
    def __init__(self,subject,to,cc,body):
        self.subject = subject
        self.to=to
        self.cc=cc
        self.body=body

class eMailParser(BaseModel):
    subject:str=Field(description="Subject Of the Email")
    body:str=Field(description="Body of the email")

class Sentiment(BaseModel):
    sentiment:str=Field(description="Sentiment of the email")
    urgency:str=Field(description="Urgency of the email")

class Reflection(BaseModel):
    critique:str=Field(description="What is missing in the response")
    superflows:str=Field(description="What is extra and unnecessary content need to be removed")