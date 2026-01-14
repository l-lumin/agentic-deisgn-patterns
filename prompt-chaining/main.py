from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    temperature=0,
)

prompt_extract = ChatPromptTemplate.from_template(
    "Extract the technical specifications from the following text: \n\n{text_input}"
)

prompt_transform = ChatPromptTemplate.from_template(
    "Transform the following specifications into a JSON object with 'cpu', 'ram', and 'storage' as keys: \n\n{specifications}"
)

extraction_chain = prompt_extract | llm | StrOutputParser()
full_chain = (
    {"specifications": extraction_chain} | prompt_transform | llm | StrOutputParser()
)

input_text = "The new smartphone features a 2.8 GHz octa-core processor, 8 GB of RAM, and 256 GB of internal storage."

result = full_chain.invoke({"text_input": input_text})
print(result)