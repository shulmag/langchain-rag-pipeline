import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import create_extraction_chain
from pydantic import BaseModel, create_model, validator
from typing import List, Optional
import json
import time
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser

from municipal_bond_issue_information_model import MunicipalBondOfficialStatementInformation

load_dotenv()  # Load environment variables from .env




def extract_bond_information_from_pdf(pdf_filepath: str) -> MunicipalBondOfficialStatementInformation:
    """
    Loads a PDF file, sends it to an LLM, and returns a populated 
    MunicipalBondOfficialStatementInformation data structure.
    """


    # Load the file while starting a timer to measure the time taken to load the fil



    start_time = time.time()

    loader = PyPDFLoader(pdf_filepath)
    docs = loader.load()

    end_time = time.time()

    execution_time = end_time - start_time
    print(f"PDF Load time: {execution_time:.2f} seconds")

    # Set up a parser
    parser = PydanticOutputParser(pydantic_object=MunicipalBondOfficialStatementInformation)

    #print("Format instructions: ", parser.get_format_instructions())

    # Define a custom prompt to provide instructions and any additional context.
    # 1) You can add examples into the prompt template to improve extraction quality
    # 2) Introduce additional parameters to take context into account (e.g., include metadata
    #    about the document from which the text was extracted.)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert extraction algorithm. "
                "Only extract relevant information from the text. "
                "If you do not know the value of an attribute asked to extract, "
                "return null for the attribute's value."
                "{format_instructions}",
            ),
            # Please see the how-to about improving performance with
            # reference examples.
            # MessagesPlaceholder('examples'),
            ("human", "{text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    # Note: langchain-google integration currently blocked by: https://github.com/langchain-ai/langchain-google/pull/407
    # llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)

    #llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

    runnable = prompt | llm.with_structured_output(schema=MunicipalBondOfficialStatementInformation, include_raw=True)
    result = runnable.invoke({"text": docs})

    if result['parsing_error']:
        print("Parsing error detected. Please check the error message below.")
        print(result['parsing_error'])

        raw_result : AIMessage = result['raw']
        parsed_result = result['parsed']
        parsing_error = result['parsing_error']

        #json_string = raw_result.tool_calls[0]

        # write json_string into raw.json
        #with open('raw.json', 'w') as f:
        #    f.write(json_string)

        print("\n#### RAW RESULT ####\n")

        print(raw_result)

        print("\n#### PARSING ERROR ####\n")
        
        print(result['parsing_error'])

        return
    else:
        print("No parsing error detected.")



    #print(json_string)

    # If you want to keep it as a string instead of a dictionary:
    # json_output = json_string

    # To see the result:
    #print(json_output)
    # Validate and parse the result into the Pydantic data structure

    print("Parsed result is of type: ", type(result['parsed']))

    return result['parsed']

# Example usage:
if __name__ == "__main__":
    filepath = "statements/677522V92.pdf"
    bond_info = extract_bond_information_from_pdf(filepath)

    print(bond_info.json(indent=4))