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
from pydantic.v1.error_wrappers import ValidationError
from typing import List, Tuple, Optional
from pydantic.v1 import BaseModel, ValidationError
import re
from datetime import datetime
import dateparser

load_dotenv()  # Load environment variables from .env



class BondYieldTableItem(BaseModel):
    CUSIP: Optional[str] = None
    SeriesName: Optional[str] = None
    CouponRate: Optional[float] = None
    Yield: Optional[float] = None
    MaturityDate: Optional[datetime] = None

class BondYieldTableInfo(BaseModel):
    bonds: List[BondYieldTableItem]

class BondCallabilityInfo(BaseModel):
    CUSIP: str = None
    IsCallable: Optional[bool] = None
    CallableAtParValue: Optional[bool] = None
    CallableAtCAV: Optional[bool] = None
    CallableAtMakeWholeValue: Optional[bool] = None
    CallableSpecificDates: Optional[List[datetime]] = None

class DenormalizedBondInfo(BaseModel):
    CUSIP: str = None
    SeriesName: str = None
    CouponRate: Optional[float] = None
    Yield: Optional[float] = None
    MaturityDate: Optional[datetime] = None
    IsCallable: Optional[bool] = None
    CallableAtParValue: Optional[bool] = None
    CallableAtCAV: Optional[bool] = None
    CallableAtMakeWholeValue: Optional[bool] = None
    CallableSpecificDates: Optional[List[datetime]] = None
    GoogleCloudObject: Optional[str] = None
    IncorporatedStateCode: Optional[str] = None
    SerialTerm: Optional[str] = None



def is_valid_table_row(line):
    # Check if the line starts and ends with '|' and contains at least one more '|'
    return line.strip().startswith('|') and line.strip().endswith('|') and '|' in line.strip()[1:-1]

def extract_data_lines(markdown_table):
    # Split the table into lines
    lines = markdown_table.strip().split('\n')
    
    # Find the separator line
    separator_index = next((i for i, line in enumerate(lines) if '|---' in line), -1)
    
    if separator_index == -1:
        raise ValueError("No valid markdown table found in the input")
    
    # Start from the line after the separator
    data_lines = []
    for line in lines[separator_index + 1:]:
        if is_valid_table_row(line):
            data_lines.append(line)
        else:
            # Stop processing if we encounter a non-table line
            break
    
    return data_lines

def parse_top_level_bond_info_table(markdown_table: str) -> BondYieldTableInfo:    
    # Remove the header and separator lines
    data_lines = extract_data_lines(markdown_table)
    
    bonds = []
    for line in data_lines:
        # Split the line into columns
        columns = [col.strip() for col in re.split(r'\s*\|\s*', line.strip('|'))]
        
        # Parse the coupon rate
        try:
            coupon_rate = float(columns[2].strip('%')) / 100
        except ValueError:
            print(f"Error for CUSIP {columns[0]}: Unable to convert coupon rate for:  '{columns[2]}' to float.")
            coupon_rate = None

        # Parse the yield value
        try:
            yield_value = float(columns[3].strip('%')) / 100
        except ValueError:
            print(f"Error for CUSIP {columns[0]}: Unable to convert yield value for:  '{columns[2]}' to float.")
            yield_value = None


        try:
            maturity_date = dateparser.parse(columns[4])
        except Exception as e:
            print(f"Unexpected error parsing maturity date: {str(e)}")
            maturity_date = None
        
        # Create a BondInfo object
        bond = BondYieldTableItem(
            CUSIP=columns[0],
            SeriesName=columns[1],
            CouponRate = coupon_rate,
            Yield=yield_value,
            MaturityDate=maturity_date
        )
        bonds.append(bond)
    
    # Create and return the TopLevelBondInfo object
    return BondYieldTableInfo(bonds=bonds)


class ErrorString(BaseModel):
    error_message: str

class WarningString(BaseModel):
    warning_message: str

from enum import Enum
class LLM_Model(Enum):
    chatgpt4omini = 0
    chatgpt4o = 1
    claude35 = 2
    chatgpto1preview = 3

def extract_bond_information_from_pdf(pdf_filepath: str, llm_model : LLM_Model = LLM_Model.chatgpt4o) -> Tuple[BondYieldTableInfo, List[ErrorString], List[WarningString]]:
    """
    Loads a PDF file, sends it to an LLM, and returns a tuple containing:
    1. A populated DeconstructedBondInfo data structure (or None if parsing fails)
    2. A list of ErrorStrings
    3. A list of WarningStrings
    """
    
    print("****" + pdf_filepath + "****")

    errors: List[ErrorString] = []
    warnings: List[WarningString] = []

    try:
        # Load the file
        loader = PyPDFLoader(pdf_filepath)
        docs = loader.load()

        docs_string_list = [docs[i].page_content for i in range(len(docs))]
        docs_string = " ".join(docs_string_list)


        # After some experimentation, there are two tricks here that are particularly valuable:
        # 1. Sandwhich the text with start and end repeats of the instructions.
        # 2. Request the results in a table. For some reason, most LLMs seem to do better with filling in tables.
        instructions = "create a table of information about bond issues. The columns should be CUSIP (if any), Series Name (if any), Coupon or Interest Rate (if any), Yield, and Maturity Date"

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert data extraction algorithm. "
                    "Only extract relevant information from the text. "
                    "If you do not know the value of an attribute asked to extract, "
                    "return null for the attribute's value.",
                ),
                ("human", "Please use the following bond information to {instructions}: \n\n\n **** START OF BOND INFORMATION **** {text} **** END OF BOND INFORMATION **** Please use the preceeding bond information to {instructions}"),
            ]
        ).partial(instructions=instructions)

        #print(prompt)

        if llm_model == LLM_Model.chatgpt4omini:
            llm = ChatOpenAI(model="gpt-4o-mini-v2", temperature=0)
        elif llm_model == LLM_Model.chatgpt4o:
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
        elif llm_model == LLM_Model.claude35:
            llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

        # Cut the docs string down to size if it's too big for the model.
        # TODO: Make this different for different models.
        docs_string = docs_string[:200000]

        #save the shortened docs string to a file for debugging
        #with open("docs_string.txt", "w") as f:
            #f.write(docs_string)

        runnable = prompt | llm
        result : AIMessage = runnable.invoke({"text": docs_string})

        raw_result = result.content

        print("**** RAW RESULT ****")
        print(raw_result)

        print ("**** END OF RAW RESULT ****")

        bond_info : BondYieldTableInfo = parse_top_level_bond_info_table(raw_result)

        return bond_info, errors, warnings

    except Exception as e:
        # Catch any unexpected errors
        errors.append(ErrorString(error_message=f"Unexpected error: {str(e)}"))
        print(e)
        return None, errors, warnings

def parse_callability_info(markdown_table: str) -> BondCallabilityInfo:
    import re
    import ast
    from datetime import datetime

    data_lines = extract_data_lines(markdown_table)
    
    # Initialize variables
    bond_info = None
    
    # Get headers from the markdown table
    lines = markdown_table.strip().split('\n')
    separator_index = next((i for i, line in enumerate(lines) if '|---' in line), -1)
    
    if separator_index == -1:
        raise ValueError("No valid markdown table found in the input")
    
    headers_line = lines[separator_index - 1]
    headers = [col.strip() for col in re.split(r'\s*\|\s*', headers_line.strip('|'))]
    
    # Process data lines
    for line in data_lines:
        columns = [col.strip() for col in re.split(r'\s*\|\s*', line.strip('|'))]
        data_dict = dict(zip(headers, columns))
        
        # Extract and process fields
        CUSIP = data_dict.get('CUSIP')
        is_callable = data_dict.get('is_callable')
        callable_at_par_value = data_dict.get('callable_at_par_value')
        callable_at_cav = data_dict.get('callable_at_cav_compound_accreted_value')
        callable_at_make_whole_value = data_dict.get('callable_at_make_whole_value')
        specific_dates_callable = data_dict.get('specific_dates_callable')
        
        # Helper function to convert 'Yes'/'No' to boolean
        def str_to_bool(s):
            return {'yes': True, 'no': False}.get(s.lower(), None) if s else None
        
        # Parse 'callable_at_make_whole_value' as bool
        callable_at_make_whole_value_bool = str_to_bool(callable_at_make_whole_value)
        
        # Parse 'specific_dates_callable' into list of datetime objects
        def parse_specific_dates(s):
            if not s:
                return None
            try:
                dates_list = ast.literal_eval(s)
                date_objects = []
                for date_str in dates_list:
                    date_obj = datetime.strptime(date_str.strip(), '%B %d, %Y')
                    date_objects.append(date_obj)
                return date_objects
            except Exception:
                return None
        
        callable_specific_dates = parse_specific_dates(specific_dates_callable)
        
        # Create BondCallabilityInfo object
        bond_info = BondCallabilityInfo(
            CUSIP=CUSIP,
            IsCallable=str_to_bool(is_callable),
            CallableAtParValue=str_to_bool(callable_at_par_value),
            CallableAtCAV=str_to_bool(callable_at_cav),
            CallableAtMakeWholeValue=callable_at_make_whole_value_bool,
            CallableSpecificDates=callable_specific_dates
        )
        break  # Only process the first data row
    
    return bond_info

def extract_callability_information_from_pdf_for_cusip(cusip : str, pdf_filepath: str, llm_model : LLM_Model = LLM_Model.chatgpt4o) -> Tuple[BondCallabilityInfo, List[ErrorString], List[WarningString]]:
    """
    Loads a PDF file, sends it to an LLM, and returns a tuple containing:
    1. A populated BondCallabilityInfo data structure (or None if parsing fails)
    2. A list of ErrorStrings
    3. A list of WarningStrings
    """
    
    print("****" + pdf_filepath + "****")

    errors: List[ErrorString] = []
    warnings: List[WarningString] = []

    try:
        # Load the file
        loader = PyPDFLoader(pdf_filepath)
        docs = loader.load()

        docs_string_list = [docs[i].page_content for i in range(len(docs))]
        docs_string = " ".join(docs_string_list)


        # After some experimentation, there are two tricks here that are particularly valuable:
        # 1. Sandwich the text with start and end repeats of the instructions.
        # 2. Request the results in a table. For some reason, most LLMs seem to do better with filling in tables.
        instructions = f"""extract information about CUSIP identifier of {cusip}.  Please summarize the most important information about the call options for that CUSIP, including whether or not it is callable, and if it is callable, when is it first callable, what is the call schedule, what is the type of call (par vs make whole vs cav  vs other), call redemption type, and anything important about the call price.
Your response should include first a narrative text summary followed by a table with the following columns: CUSIP, is_callable, callable_at_par_value, callable_at_cav_compound_accreted_value, callable_at_make_whole_value, when_callable, specific_dates_callable.

Note that when_callable should be one of the following values: 
        "Unknown",
        "Any Time",
        "On Payment Dates",
        "Monthly",
        "Not callable in-whole",
        "Specific Dates",
        "On record date",
        "Any interest adjustment date",
        "Quarterly",
        "Semi-annually",
        "Under Certain Circumstances",
        "Payable on Dividend Dates" 

Note that "On Payment Dates" means on every payment date and should only be used when the bond is callable on every bond payment date.        

specific_dates_callable should only be populated when the when_callable value is "Specific Dates" and should be a list of dates.  If the when_callable value is not "Specific Dates", specific_dates_callable should be null.

Be very careful to ensure that the information in the table matches the information in the narrative text summary. 
        """

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert data extraction algorithm. "
                    "Only extract relevant information from the text. "
                    "If you do not know the value of an attribute asked to extract, "
                    "return null for the attribute's value.",
                ),
                ("human", "Please use the following bond information to {instructions}: \n\n\n **** START OF BOND INFORMATION **** {text} **** END OF BOND INFORMATION **** Please use the preceeding bond information to {instructions}"),
            ]
        ).partial(instructions=instructions)

        #print(prompt)

        if llm_model == LLM_Model.chatgpt4omini:
            llm = ChatOpenAI(model="gpt-4o-mini-v2", temperature=0)
        elif llm_model == LLM_Model.chatgpt4o:
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
        elif llm_model == LLM_Model.claude35:
            llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

        # Cut the docs string down to size if it's too big for the model.
        # TODO: Make this different for different models.
        docs_string = docs_string[:200000]

        #save the shortened docs string to a file for debugging
        #with open("docs_string.txt", "w") as f:
            #f.write(docs_string)

        runnable = prompt | llm
        result : AIMessage = runnable.invoke({"text": docs_string})

        raw_result = result.content

        print(f"**** CUSIP {cusip} RAW RESULT ****")
        print(raw_result)

        print (f"**** END OF {cusip} RAW RESULT ****")

        bond_info : BondCallabilityInfo = parse_callability_info(raw_result)

        return bond_info, errors, warnings

    except Exception as e:
        # Catch any unexpected errors
        errors.append(ErrorString(error_message=f"Unexpected error: {str(e)}"))
        print(e)
        return None, errors, warnings

def extract_all_details_for_cusip(cusip : str, pdf_filepath: str, llm_model : LLM_Model = LLM_Model.chatgpto1preview) -> Tuple[str, List[ErrorString], List[WarningString]]:
    """
    Loads a PDF file, sends it to an LLM, and returns a tuple containing:
    1. A populated BondCallabilityInfo data structure (or None if parsing fails)
    2. A list of ErrorStrings
    3. A list of WarningStrings
    """
    
    print("****" + pdf_filepath + "****")

    errors: List[ErrorString] = []
    warnings: List[WarningString] = []

    try:
        # Load the file
        loader = PyPDFLoader(pdf_filepath)
        docs = loader.load()

        docs_string_list = [docs[i].page_content for i in range(len(docs))]
        docs_string = " ".join(docs_string_list)


        # After some experimentation, there are two tricks here that are particularly valuable:
        # 1. Sandwich the text with start and end repeats of the instructions.
        # 2. Request the results in a table. For some reason, most LLMs seem to do better with filling in tables.
        instructions = f"""extract information about CUSIP identifier of {cusip}.  

As background infomration, assume that today's date is: """ + datetime.now().strftime("%B %d, %Y") + """

First, write a paragraph summarizing everything you can find in the PDF that relates to this particular CUSIP and callability or redeemability of that bond.  Include especially anything about a first call date, a call schedule, and any special case redemption or call provisions. Everything related to the bond callability should be included.

Finally, use the PDF and the information from the callability summary to output the following information:

* CUSIP: The CUSIP of the bond
* Issuer: The name of the issuer of the bond
* Series Name: The name of the series of the bond
* Coupon Rate: The coupon rate of the bond
* Yield: The yield of the bond
* Maturity Date: The maturity date of the bond
* Is Callable: Whether the bond is callable
* Call Schedule: The schedule of the bond's callability (or N/A)
* Call Type: The type of call (par, make whole, etc.)
* Next Call Date: The next date the bond can be called

"""

        if llm_model == LLM_Model.chatgpto1preview:
            system_role = "user"
        else:
            system_role = "system"

        prompt = ChatPromptTemplate.from_messages(
            [
            (
                system_role,
                    "You are an expert data extraction algorithm. "
                    "Only extract relevant information from the text. "
                    "If you do not know the value of an attribute asked to extract, "
                    "return null for the attribute's value.",
                ),
                ("human", "Please use the following bond information to {instructions}: \n\n\n **** START OF BOND INFORMATION **** {text} **** END OF BOND INFORMATION **** Please use the preceeding bond information to {instructions}"),
            ]
        ).partial(instructions=instructions)

        #print(prompt)

        if llm_model == LLM_Model.chatgpt4omini:
            llm = ChatOpenAI(model="gpt-4o-mini-v2", temperature=0)
        elif llm_model == LLM_Model.chatgpt4o:
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
        elif llm_model == LLM_Model.claude35:
            llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        elif llm_model == LLM_Model.chatgpto1preview:
            llm = ChatOpenAI(model="o1-preview", temperature=1)

        # Cut the docs string down to size if it's too big for the model.
        # TODO: Make this different for different models.
        docs_string = docs_string[:200000]

        #save the shortened docs string to a file for debugging
        #with open("docs_string.txt", "w") as f:
            #f.write(docs_string)

        runnable = prompt | llm
        result : AIMessage = runnable.invoke({"text": docs_string})

        raw_result = result.content

        print(f"**** CUSIP {cusip} RAW RESULT ****")
        print(raw_result)

        print (f"**** END OF {cusip} RAW RESULT ****")

        return raw_result, errors, warnings

    except Exception as e:
        # Catch any unexpected errors
        errors.append(ErrorString(error_message=f"Unexpected error: {str(e)}"))
        print(e)
        return None, errors, warnings

# Official Statements can be found in gcloud under ficc_dev: official_statement_municipal_bonds/OS/
# We will use the gcloud API to list the files, download them one at a time and process them.
from google.cloud import storage
from google.api_core.exceptions import GoogleAPIError
from google.oauth2 import service_account

def get_storage_client():
    """
    Create a Google Cloud Storage client using credentials.
    """
    
    credentials = service_account.Credentials.from_service_account_file("service_account_credentials.json")
    return storage.Client(credentials=credentials)

def list_bucket_objects(bucket_name, prefix, limit=1000000):
    """
    List objects in a Google Cloud Storage bucket, ordered by timestamp descending.
    This function does not require storage.buckets.get permission.
    
    :param bucket_name: Name of the bucket
    :param prefix: Prefix to filter objects (folder path)
    :param limit: Maximum number of objects to return
    :return: List of object names
    """
    try:
        # Initialize the client using credentials from .env
        client = get_storage_client()

        # List objects in the bucket with the given prefix
        blobs = client.list_blobs(bucket_name, prefix=prefix)

        # Convert to list and sort by timestamp in descending order
        sorted_blobs = sorted(list(blobs), key=lambda x: x.time_created, reverse=True)

        # Get the names of the first 'limit' objects
        object_names = [blob.name for blob in sorted_blobs[:limit]]

        return object_names

    except GoogleAPIError as e:
        print(f"An error occurred: {e}")
        return []
    

import sqlite3
import hashlib


def extract_issuer_information_from_pdf(pdf_filepath: str, llm_model : LLM_Model = LLM_Model.chatgpt4o) -> Tuple[str, List[ErrorString], List[WarningString]]:
    """
    Loads a PDF file, sends it to an LLM, and returns a tuple containing:
    1. A populated DeconstructedBondInfo data structure (or None if parsing fails)
    2. A list of ErrorStrings
    3. A list of WarningStrings
    """
    
    print("**** Extracting Issuer Information for: " + pdf_filepath + "****")

    errors: List[ErrorString] = []
    warnings: List[WarningString] = []

    try:
        # Load the file
        loader = PyPDFLoader(pdf_filepath)
        docs = loader.load()

        docs_string_list = [docs[i].page_content for i in range(len(docs))]
        docs_string = " ".join(docs_string_list)


        # After some experimentation, there are two tricks here that are particularly valuable:
        # 1. Sandwhich the text with start and end repeats of the instructions.
        # 2. Request the results in a table. For some reason, most LLMs seem to do better with filling in tables.
        instructions = """
Return the most important information about the issuer of the bonds.  This should include the name of the issuer, the state in which the issuer is incorporated, the taxibility of the bonds, and a short summary of financial information about the bondholder, as well any other unusual or important information about the issuer. 
The output should be in the form of: 
Issuer: <Issuer>

State: <State>

Taxability: <Taxability>

Financial Information: <Financial Information>

Unusual Information: <Unusual Information>"""

        if llm_model == LLM_Model.chatgpto1preview:
            system_role = "user"
        else:
            system_role = "system"

        prompt = ChatPromptTemplate.from_messages(
            [
            (
                system_role,
                "You are an expert data extraction algorithm. "
                "Only extract relevant information from the text. "
                "If you do not know the value of an attribute asked to extract, "
                "return null for the attribute's value.",
            ),
            ("human", "Please use the following bond information to {instructions}: \n\n\n **** START OF BOND INFORMATION **** {text} **** END OF BOND INFORMATION **** Please use the preceeding bond information to {instructions}"),
            ]
        ).partial(instructions=instructions)

        #print(prompt)

        if llm_model == LLM_Model.chatgpt4omini:
            llm = ChatOpenAI(model="gpt-4o-mini-v2", temperature=0)
        elif llm_model == LLM_Model.chatgpt4o:
            llm = ChatOpenAI(model="gpt-4o", temperature=0)
        elif llm_model == LLM_Model.claude35:
            llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
        elif llm_model == LLM_Model.chatgpto1preview:
            llm = ChatOpenAI(model="o1-preview", temperature=0)

        # Cut the docs string down to size if it's too big for the model.
        # TODO: Make this different for different models.
        docs_string = docs_string[:200000]

        #save the shortened docs string to a file for debugging
        #with open("docs_string.txt", "w") as f:
            #f.write(docs_string)

        runnable = prompt | llm
        result : AIMessage = runnable.invoke({"text": docs_string})

        raw_result = result.content

        print("**** EXTRACT ISSUER INFO RAW RESULT ****")
        print(raw_result)

        print ("**** EXTRACT ISSUER INFO END OF RAW RESULT ****")


        return raw_result, errors, warnings

    except Exception as e:
        # Catch any unexpected errors
        errors.append(ErrorString(error_message=f"Unexpected error: {str(e)}"))
        print(e)
        return None, errors, warnings


def test_run_extraction():
    
    #filepath = "OS/677522V92.pdf"
    #filepath = "OS/112898BD2.pdf"
    #filepath = "OS/751091TG4.pdf" # No CUSIPs
    #filepath = "OS/60412AVB6.pdf"
    filepath = "temp.pdf"
    #filepath = "OS/00344NG65.pdf"

    (issuer_info_string, error_string_list, warning_string_list) = extract_issuer_information_from_pdf(filepath, llm_model=LLM_Model.chatgpt4o)
    if issuer_info_string is not None:
        print("\n#### ISSUER INFO ####\n")
        print(issuer_info_string)

        if len(warning_string_list) > 0:
            print("\n#### WARNING STRING LIST ####\n")
            for warning_string in warning_string_list:
                print(warning_string)
    else:
        print("\n#### ERROR STRING LIST ####\n")
        for error_string in error_string_list:
            print(error_string)

        exit(1)


    (bond_info, error_string_list, warning_string_list) = extract_bond_information_from_pdf(filepath, llm_model=LLM_Model.chatgpt4o)

    if bond_info is not None:
        print("\n#### BOND INFO ####\n")
        print(bond_info.json(indent=4))

        if len(warning_string_list) > 0:
            print("\n#### WARNING STRING LIST ####\n")
            for warning_string in warning_string_list:
                print(warning_string)
    else:
        print("\n#### ERROR STRING LIST ####\n")
        for error_string in error_string_list:
            print(error_string)

        exit(1)

    # for bond in bond_info.bonds:
    #     print(f"\n### PARSING CALL INFO FOR CUSIP: {bond.CUSIP} ###\n")

    #     (call_info, error_string_list, warning_string_list) = extract_callability_information_from_pdf_for_cusip(bond.CUSIP, filepath, llm_model=LLM_Model.chatgpt4o)

    #     print(call_info.json(indent=4))

    cusip = bond_info.bonds[0].CUSIP
    (cusip_details, error_string_list, warning_string_list) = extract_all_details_for_cusip(cusip, filepath, llm_model=LLM_Model.chatgpto1preview)

    if cusip_details is not None:
        print("\n#### CUSIP DETAILS ####\n")
        print(cusip_details)

        if len(warning_string_list) > 0:
            print("\n#### WARNING STRING LIST ####\n")
            for warning_string in warning_string_list:
                print(warning_string)
    else:
        print("\n#### ERROR STRING LIST ####\n")
        for error_string in error_string_list:
            print(error_string)

        exit(1)



def download_blob(bucket_name, source_blob_name, destination_file_name):
    """Downloads a blob from the bucket."""
    storage_client = get_storage_client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)

    print(f"Blob {source_blob_name} downloaded to {destination_file_name}.")

def get_cached_filename_list() -> List[str]:
    """
    Queries the SQLite database and returns a list of cached PDF filenames.
    If the database file doesn't exist, returns an empty list.
    
    Returns:
        List[str]: A list of PDF filenames that have been cached in the database.
    """
    # Check if the database file exists
    if not os.path.exists('ficc.sqlite'):
        print("Database file 'ficc.sqlite' does not exist. Returning an empty list.")
        return []

    # Connect to SQLite database
    conn = sqlite3.connect('ficc.sqlite')
    cursor = conn.cursor()

    try:
        # Query the database for all pdf_filename entries
        cursor.execute('SELECT DISTINCT pdf_filename FROM cusip WHERE pdf_filename IS NOT NULL')
        
        # Fetch all results and extract the filenames
        filenames = [row[0] for row in cursor.fetchall()]
        
        return filenames

    except sqlite3.Error as e:
        print(f"An error occurred while querying the database: {e}")
        return []

    finally:
        # Ensure the database connection is closed
        conn.close()

from tqdm import tqdm
def parse_all_bucket_objects():
    bucket_name = "official_statement_municipal_bonds"
    prefix = "OS/"
    local_directory = "OS"
    
    # Ensure the local directory exists
    os.makedirs(local_directory, exist_ok=True)

    # Get the list of already processed files
    cached_filenames = set(get_cached_filename_list())
    print(f"Found {len(cached_filenames)} already processed files in the cache.")

    # Get the list of files from Google Cloud Storage
    official_statement_gcloud_objects = list_bucket_objects(bucket_name, prefix)
    print(f"Found {len(official_statement_gcloud_objects)} objects in {bucket_name}/{prefix}")

    # Filter out already processed files
    files_to_process = [obj for obj in official_statement_gcloud_objects if os.path.basename(obj) not in cached_filenames]
    print(f"{len(files_to_process)} files need processing.")

    # Create a tqdm progress bar
    with tqdm(total=len(files_to_process), desc="Processing files", unit="file") as pbar:
        for obj_name in files_to_process:
            # Extract the filename from the object name
            filename = os.path.basename(obj_name)
            local_path = os.path.join(local_directory, filename)
            
            # Check if the file exists locally
            if not os.path.exists(local_path):
                pbar.set_postfix_str(f"Downloading {filename}")
                download_blob(bucket_name, obj_name, local_path)
            else:
                pbar.set_postfix_str(f"File exists: {filename}")
            
            # Process the file
            pbar.set_postfix_str(f"Processing {filename}")
            try:
                bond_info, errors, warnings = extract_bond_information_from_pdf(local_path, "gpt-4o-mini-v2")
                
                
                if bond_info:
                    status = "Success"
                    if warnings:
                        status += f" ({len(warnings)} warnings)"
                else:
                    status = f"Failed ({len(errors)} errors)"
                    if warnings:
                        status += f" ({len(warnings)} warnings)"
                pbar.set_postfix_str(f"{filename}: {status}")
            except Exception as e:
                pbar.set_postfix_str(f"{filename}: Error - {str(e)}")
            
            # Update the progress bar
            pbar.update(1)

    print("Processing complete.")


if __name__ == "__main__":
    test_run_extraction()
    exit(0)
    
    
    