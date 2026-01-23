import asyncio
import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
    )
except Exception as e:
    print(f"Error initializing LLM: {e}")

# Define Independent Chain
summarize_chain = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant that summarizes text concisely.",
            ),
            ("user", "{topic}"),
        ]
    )
    | llm
    | StrOutputParser()
)

questions_chain = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant that generates insightful questions about a given topic.",
            ),
            ("user", "{topic}"),
        ]
    )
    | llm
    | StrOutputParser()
)

terms_chain = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant that lists key terms related to a given topic.",
            ),
            ("user", "{topic}"),
        ]
    )
    | llm
    | StrOutputParser()
)


# Build the Parallel + Synthesis Chain
map_chain = RunnableParallel(
    {
        "summary": summarize_chain,
        "questions": questions_chain,
        "key_terms": terms_chain,
        "topic": RunnablePassthrough(),
    }
)

synthesis_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """Base on the following information:
        Summary: {summary}
        Related Questions: {questions}
        Key Terms: {key_terms}
         Synthesize a comprehensive answer."""),
         ("user", "Original Topic: {topic}"),
    ]
)

full_parallel_chain = (
    map_chain
    | synthesis_prompt
    | llm
    | StrOutputParser()
)

async def run_parallel(topic: str) -> None:
    print(f"Processing topic: {topic}")
    try:
        response = await full_parallel_chain.ainvoke({"topic": topic})
        print(f"Response for topic '{topic}':\n{response}\n")
    except Exception as e:
        print(f"Error processing topic '{topic}': {e}")

if __name__ == "__main__":
    topics = [
        "The impact of artificial intelligence on modern healthcare.",
        "Advancements in renewable energy technologies.",
        "The role of blockchain in enhancing cybersecurity.",
    ]

    asyncio.run(
        run_parallel(topics[0])
    )


