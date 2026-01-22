from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch
from dotenv import load_dotenv

load_dotenv()

try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
    )
except Exception as e:
    print(f"Error initializing LLM: {e}")
    llm = None

# Define simulated sub-agents


def booking_handler(request: str) -> str:
    print("\n--- DELEGATING TO BOOKING HANDLER ---\n")
    return f"Booking Hanlder processed request: '{request}'. Result: Simulated booking action."


def info_handler(request: str) -> str:
    print("\n--- DELEGATING TO INFO HANDLER ---\n")
    return f"Info Handler processed request: '{request}'. Result: Simulated information retrieval."


def unclear_handler(request: str) -> str:
    print("\n--- HANDLING UNCLEAR HANDLER ---\n")
    return f"Coordinator could not delegate request: '{request}'. Please clarify your request."


# Define coordinator router chain
coordinator_router_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Analyze the user's request and determine which specialist handler should process it.
     - If the request is related to booking flights or hotels, output 'booker'.
     - For all other general information questions, output 'info'.
     - If the request is unclear or doesn't fir either category , output 'unclear'.""",
        ),
        ("user", "{request}"),
    ]
)

if llm:
    coordinator_router_chain = coordinator_router_prompt | llm | StrOutputParser()

# Define the delegation logic
branches = {
    "booker": RunnablePassthrough.assign(
        output=lambda x: booking_handler(x["request"]["request"])
    ),
    "info": RunnablePassthrough.assign(
        output=lambda x: info_handler(x["request"]["request"])
    ),
    "unclear": RunnablePassthrough.assign(
        output=lambda x: unclear_handler(x["request"]["request"])
    ),
}


delegation_branch = RunnableBranch(
    (lambda x: x["decision"].strip() == "booker", branches["booker"]),
    (lambda x: x["decision"].strip() == "info", branches["info"]),
    branches["unclear"],  # default case,
)

# Combine into full routing chain
coordinator_agent = (
    {
        "decision": coordinator_router_chain,
        "request": RunnablePassthrough(),
    }
    | delegation_branch
    | (lambda x: x["output"])
)

def main():
    if not llm:
        print("LLM is not initialized. Exiting.")
        return

    # Example user requests
    user_requests = [
        "I would like to book a flight to Paris next month.",
        "Can you tell me the capital of France?",
        "Blah blah blah",
    ]

    for request in user_requests:
        print(f"\nUser Request: {request}")
        result = coordinator_agent.invoke({"request": request})
        print(f"Result: {result}")

if __name__ == "__main__":
    main()
