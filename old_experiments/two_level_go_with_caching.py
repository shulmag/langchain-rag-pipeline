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

from deconstructed_bond_types import DeconstructedBondInfo, DeconstructedBondSeriesInfo, DeconstructedBondIssueInfo

load_dotenv()  # Load environment variables from .env




from typing import List, Tuple, Optional
from pydantic import BaseModel, ValidationError

class ErrorString(BaseModel):
    error_message: str

class WarningString(BaseModel):
    warning_message: str

def extract_bond_information_from_pdf(pdf_filepath: str) -> Tuple[Optional[DeconstructedBondInfo], List[ErrorString], List[WarningString]]:
    """
    Loads a PDF file, sends it to an LLM, and returns a tuple containing:
    1. A populated DeconstructedBondInfo data structure (or None if parsing fails)
    2. A list of ErrorStrings
    3. A list of WarningStrings
    """
    errors: List[ErrorString] = []
    warnings: List[WarningString] = []

    try:
        # Load the file
        loader = PyPDFLoader(pdf_filepath)
        docs = loader.load()

        docs_string_list = [docs[i].page_content for i in range(len(docs))]
        docs_string = " ".join(docs_string_list)

        # Set up a parser
        parser = PydanticOutputParser(pydantic_object=DeconstructedBondInfo)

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
                ("human", "{text}"),
            ]
        ).partial(format_instructions=parser.get_format_instructions())

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

        # Cut the docs string down to size if it's too big for the model.
        docs_string = docs_string[:200000]

        runnable = prompt | llm.with_structured_output(schema=DeconstructedBondInfo, include_raw=True)
        result = runnable.invoke({"text": docs_string})

        if result['parsing_error']:
            print("Parsing error detected. Please check the error message below.")
            print(result['parsing_error'])

            raw_result: AIMessage = result['raw']
            parsing_error: ValidationError = result['parsing_error']

            print("\n#### RAW RESULT ####\n")
            print(raw_result)

            print("\n#### PARSING ERROR ####\n")
            print(result['parsing_error'])

            errors.append(ErrorString(error_message=f"Parsing error: {str(parsing_error)}"))
            return None, errors, warnings
        else:
            print("No parsing error detected.")

        deconstructed_bond_info : DeconstructedBondInfo = result['parsed']

        if deconstructed_bond_info.cusip_prefix_list is None:
            errors.append(ErrorString(error_message="No CUSIP prefixes found. Unable to proceed."))
            return None, errors, warnings

        # Process CUSIP prefixes
        unique_prefixes = set()
        for cusip_prefix in deconstructed_bond_info.cusip_prefix_list:
            if cusip_prefix and cusip_prefix.strip():  # Check if the prefix is not empty or just whitespace
                cleaned_prefix = cusip_prefix.strip()
                if len(cleaned_prefix) == 6:
                    unique_prefixes.add(cleaned_prefix)
                else:
                    warnings.append(WarningString(warning_message=f"CUSIP prefix '{cleaned_prefix}' is not 6 characters long and was excluded."))
        deconstructed_bond_info.cusip_prefix_list = list(unique_prefixes)  # Convert set back to list
        
        # Process CUSIP suffixes
        unique_suffixes = set()
        for cusip_suffix in deconstructed_bond_info.cusip_suffix_list:
            if cusip_suffix and cusip_suffix.strip():  # Check if the suffix is not empty or just whitespace
                cleaned_suffix = cusip_suffix.strip()
                if len(cleaned_suffix) == 3:
                    unique_suffixes.add(cleaned_suffix)
                else:
                    warnings.append(WarningString(warning_message=f"CUSIP suffix '{cleaned_suffix}' is not 3 characters long and was excluded."))
        deconstructed_bond_info.cusip_suffix_list = list(unique_suffixes)  # Convert set back to list

        # Create combined CUSIP list
        if len(deconstructed_bond_info.cusip_prefix_list) == 1:
            prefix = deconstructed_bond_info.cusip_prefix_list[0]
            deconstructed_bond_info.cusip_list = [prefix + suffix for suffix in deconstructed_bond_info.cusip_suffix_list]
        elif len(deconstructed_bond_info.cusip_prefix_list) == 0:
            warnings.append(WarningString(warning_message="No valid CUSIP prefix found. Unable to create combined CUSIP list."))
            deconstructed_bond_info.cusip_list = []
        else:
            errors.append(ErrorString(error_message=f"Multiple CUSIP prefixes found: {deconstructed_bond_info.cusip_prefix_list}. Unable to create combined CUSIP list."))
            return None, errors, warnings

        # If we've made it this far, we have a valid DeconstructedBondInfo object
        return result['parsed'], errors, warnings

    except Exception as e:
        # Catch any unexpected errors
        errors.append(ErrorString(error_message=f"Unexpected error: {str(e)}"))
        print(e)
        return None, errors, warnings


def extract_cusip_information_from_pdf(pdf_filepath: str, cusip: str) -> DeconstructedBondIssueInfo:
    """
    Loads a PDF file, sends it to an LLM, and returns a populated 
    DeconstructedBondInfo data structure.
    """


    # Load the file while starting a timer to measure the time taken to load the file


    loader = PyPDFLoader(pdf_filepath)
    docs = loader.load()


    # Set up a parser
    parser = PydanticOutputParser(pydantic_object=DeconstructedBondIssueInfo)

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
                "You will return information ONLY about one particular Issue (CUSIP) in the document."
                "The CUSIP you are interested in is {cusip}."
                "{format_instructions}",
            ),
            # Please see the how-to about improving performance with
            # reference examples.
            # MessagesPlaceholder('examples'),
            ("human", "{text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions(), cusip=cusip)

    # Note: langchain-google integration currently blocked by: https://github.com/langchain-ai/langchain-google/pull/407
    # llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    #llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    #llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

    runnable = prompt | llm.with_structured_output(schema=DeconstructedBondIssueInfo, include_raw=True)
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
        
        print("The type of the parsing error is: ", type(result['parsing_error']))
        print(result['parsing_error'])
        
        exit(1)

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

def caching_extract_bond_information_from_pdf(pdf_filepath: str, extractor_name: str) -> Tuple[Optional[DeconstructedBondInfo], List[ErrorString], List[WarningString]]:
    # Calculate hash of PDF contents
    with open(pdf_filepath, 'rb') as f:
        pdf_hash = hashlib.sha256(f.read()).hexdigest()

    # Get the filename from the filepath
    pdf_filename = os.path.basename(pdf_filepath)

    # Connect to SQLite database
    conn = sqlite3.connect('ficc.sqlite')
    cursor = conn.cursor()

    # Create table if it doesn't exist (now including extractor_name column)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS cusip (
        pdf_hash TEXT PRIMARY KEY,
        pdf_filename TEXT,
        extractor_name TEXT,
        bond_info TEXT,
        warnings TEXT,
        errors TEXT
    )
    ''')

    # Check if we have cached results
    cursor.execute('SELECT bond_info, warnings, errors FROM cusip WHERE pdf_hash = ? AND extractor_name = ?', (pdf_hash, extractor_name))
    cached_result = cursor.fetchone()

    if cached_result:
        # If we have cached results, return them
        bond_info_json, warnings_json, errors_json = cached_result
        bond_info = DeconstructedBondInfo.parse_raw(bond_info_json) if bond_info_json else None
        warnings = [WarningString(warning_message=w) for w in json.loads(warnings_json)]
        errors = [ErrorString(error_message=e) for e in json.loads(errors_json)]
        conn.close()
        return bond_info, errors, warnings

    # If no cached results, call the extraction function
    bond_info, errors, warnings = extract_bond_information_from_pdf(pdf_filepath)

    # Cache the results (now including extractor_name)
    cursor.execute(
        'INSERT OR REPLACE INTO cusip (pdf_hash, pdf_filename, extractor_name, bond_info, warnings, errors) VALUES (?, ?, ?, ?, ?, ?)',
        (
            pdf_hash,
            pdf_filename,
            extractor_name,
            bond_info.json() if bond_info else None,
            json.dumps([w.warning_message for w in warnings]),
            json.dumps([e.error_message for e in errors])
        )
    )
    conn.commit()
    conn.close()

    return bond_info, errors, warnings

def test_run_extraction():
    
    #filepath = "OS/677522V92.pdf"
    #filepath = "OS/112898BD2.pdf"
    #filepath = "OS/751091TG4.pdf"
    filepath = "OS/60412AVB6.pdf"
    (bond_info, error_string_list, warning_string_list) = caching_extract_bond_information_from_pdf(filepath, "gpt-4o-mini-v1")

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

    exit(0)

    # Now that we have top-level info, go through bond_info.series and extract info about each series
    for series in bond_info.series:
        print(f"\n#### PARSING FOR SERIES: {series.series_name} ####\n")
        
        for cusip in series.cusip_list_for_series:
            print(f"\n#### PARSING FOR ISSUE: {cusip} ####\n")

            # Extract information about this issue
            issue_info = extract_cusip_information_from_pdf(filepath, cusip)

            print("\n#### ISSUE INFO ####\n")
            print(issue_info.json(indent=4))
    

from dotenv import load_dotenv
load_dotenv()

def download_blob(bucket_name, source_blob_name, destination_file_name):
    """Downloads a blob from the bucket."""
    storage_client = get_storage_client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)

    #print(f"Blob {source_blob_name} downloaded to {destination_file_name}.")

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

if __name__ == "__main__":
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
                bond_info, errors, warnings = caching_extract_bond_information_from_pdf(local_path, "gpt-4o-mini-v1")
                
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