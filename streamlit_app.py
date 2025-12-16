import streamlit as st
import pandas as pd
import re
import hashlib

# Import the necessary functions and classes from go.py
from go import (
    extract_bond_information_from_pdf,
    extract_all_details_for_cusip,
    extract_issuer_information_from_pdf,
    ErrorString,
    WarningString,
    LLM_Model
)

def format_yield(yield_value):
    """
    Format the yield value as a percentage string, removing any trailing non-numeric characters.
    """
    if yield_value is None:
        return "N/A"

    if isinstance(yield_value, str):
        # Match a float number at the start of the string
        match = re.match(r'^[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', yield_value.strip())
        if match:
            yield_str = match.group()
            try:
                yield_float = float(yield_str)
            except ValueError:
                return "N/A"
        else:
            return "N/A"
    elif isinstance(yield_value, (int, float)):
        yield_float = yield_value
    else:
        return "N/A"

    # Format yield as percentage
    return f"{yield_float:.2%}"

def main():
    st.title("Bond Information Extractor")

    uploaded_file = st.file_uploader("Choose an Official Statement PDF file", type="pdf")

    if uploaded_file is not None:
        # Read the content of the uploaded file
        uploaded_file_content = uploaded_file.getvalue()
        uploaded_file_hash = hashlib.md5(uploaded_file_content).hexdigest()

        # Save the uploaded file temporarily
        pdf_path = "temp.pdf"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file_content)

        # Check if a new file has been uploaded and reset session state accordingly
        if 'uploaded_file_hash' not in st.session_state or st.session_state.uploaded_file_hash != uploaded_file_hash:
            st.session_state.uploaded_file_hash = uploaded_file_hash
            # Reset the session state variables
            st.session_state.issuer_info = None
            st.session_state.issuer_errors = None
            st.session_state.issuer_warnings = None
            st.session_state.bond_info = None
            st.session_state.bond_errors = None
            st.session_state.bond_warnings = None
            st.session_state.details_info = {}  # Reset details_info
            st.session_state.selected_cusip = None  # Reset the selected CUSIP

        llm_model = LLM_Model.chatgpt4o  # You can make this selectable in the UI if needed

        # Initialize session state variables if they don't exist
        if 'issuer_info' not in st.session_state:
            st.session_state.issuer_info = None
            st.session_state.issuer_errors = None
            st.session_state.issuer_warnings = None

        if 'bond_info' not in st.session_state:
            st.session_state.bond_info = None
            st.session_state.bond_errors = None
            st.session_state.bond_warnings = None

        if 'details_info' not in st.session_state:
            st.session_state.details_info = {}

        if 'selected_cusip' not in st.session_state:
            st.session_state.selected_cusip = None

        # Placeholder for issuer information header and content
        issuer_info_header = st.empty()
        issuer_info_content = st.empty()

        # Placeholder for bond information header and table
        bond_info_header = st.empty()
        bond_info_placeholder = st.empty()
        # Placeholder for detailed information
        detailed_info_placeholder = st.empty()

        # Extract issuer information if not already extracted
        if st.session_state.issuer_info is None:
            issuer_info_header.write("#### Extracting Issuer Information...")
            with st.spinner('Extracting issuer information... This may take a few moments.'):
                issuer_info, issuer_errors, issuer_warnings = extract_issuer_information_from_pdf(pdf_path, llm_model)
                st.session_state.issuer_info = issuer_info
                st.session_state.issuer_errors = issuer_errors
                st.session_state.issuer_warnings = issuer_warnings
            # After extraction, update the header
            issuer_info_header.write("### Issuer Information")
        else:
            issuer_info = st.session_state.issuer_info
            issuer_errors = st.session_state.issuer_errors
            issuer_warnings = st.session_state.issuer_warnings
            issuer_info_header.write("### Issuer Information")

        # Display the issuer information
        with issuer_info_content.container():
            if issuer_info:
                # Escape dollar signs in the markdown content
                issuer_info = issuer_info.replace('$', '\\$')

                st.write(issuer_info)
            else:
                st.warning("No issuer information found.")

            # Display any errors or warnings from issuer extraction
            if issuer_errors:
                st.error("Errors occurred during issuer information extraction:")
                for error in issuer_errors:
                    st.error(error.error_message)

            if issuer_warnings:
                st.warning("Warnings during issuer information extraction:")
                for warning in issuer_warnings:
                    st.warning(warning.warning_message)

        # Extract bond information if not already extracted
        if st.session_state.bond_info is None:
            bond_info_header.write("#### Extracting Bond Information...")
            with st.spinner('Extracting bond information... This may take a few moments.'):
                bond_info, errors, warnings = extract_bond_information_from_pdf(pdf_path, llm_model)
                st.session_state.bond_info = bond_info
                st.session_state.bond_errors = errors
                st.session_state.bond_warnings = warnings
            # After extraction, update the header
            bond_info_header.write("### Overall Bond Information")
        else:
            bond_info = st.session_state.bond_info
            errors = st.session_state.bond_errors
            warnings = st.session_state.bond_warnings
            bond_info_header.write("### Overall Bond Information")

        # Display the bond information within its placeholder
        with bond_info_placeholder.container():
            if bond_info:
                # Convert bond info to DataFrame for easy display
                bonds_data = []
                for bond in bond_info.bonds:
                    bonds_data.append({
                        "CUSIP": bond.CUSIP,
                        "Series Name": bond.SeriesName,
                        "Yield": format_yield(bond.Yield),
                        "Maturity Date": bond.MaturityDate.strftime("%B %d, %Y"),
                    })

                df = pd.DataFrame(bonds_data)

                # Display the bond information with buttons
                for idx, row in df.iterrows():
                    cusip = row['CUSIP']
                    col1, col2, col3, col4, col5 = st.columns([2, 4, 2, 3, 3])
                    with col1:
                        st.write(row['CUSIP'])
                    with col2:
                        st.write(row['Series Name'])
                    with col3:
                        st.write(row['Yield'])
                    with col4:
                        st.write(row['Maturity Date'])
                    with col5:
                        button_label = "Get Detailed Series Information"
                        if st.button(button_label, key=f"btn_{cusip}"):
                            # Set the selected CUSIP in session state
                            st.session_state.selected_cusip = cusip
                            # Clear the detailed info placeholder immediately
                            detailed_info_placeholder.empty()

                # Display any errors or warnings from bond information extraction
                if errors:
                    st.error("Errors occurred during bond information extraction:")
                    for error in errors:
                        st.error(error.error_message)

                if warnings:
                    st.warning("Warnings during bond information extraction:")
                    for warning in warnings:
                        st.warning(warning.warning_message)
            else:
                st.warning("No bond information found.")

        # Display the detailed information at the bottom
        if st.session_state.selected_cusip:
            cusip = st.session_state.selected_cusip
            details_data = st.session_state.details_info.get(cusip)

            with detailed_info_placeholder.container():
                st.write(f"## Detailed Information for CUSIP: {cusip}")

                # If details data not yet retrieved, extract it here
                if details_data is None:
                    with st.spinner(f'Extracting detailed information for CUSIP {cusip}...'):
                        # Call the function to get detailed info for this CUSIP
                        details_markdown, details_errors, details_warnings = extract_all_details_for_cusip(
                            cusip, pdf_path, llm_model)

                        # Store the details data in session state
                        details_data = {
                            "CUSIP": cusip,
                            "DetailsMarkdown": details_markdown,
                            "Errors": details_errors,
                            "Warnings": details_warnings,
                        }
                        st.session_state.details_info[cusip] = details_data

                # Display the detailed information
                if details_data:
                    # Escape dollar signs in the markdown content
                    details_markdown = details_data["DetailsMarkdown"].replace('$', '\\$')

                    st.markdown(details_markdown, unsafe_allow_html=True)

                    # Display any errors or warnings from details extraction
                    if details_data["Errors"]:
                        st.error(f"Errors occurred during details extraction for CUSIP {cusip}:")
                        for error in details_data["Errors"]:
                            st.error(error.error_message)

                    if details_data["Warnings"]:
                        st.warning(f"Warnings during details extraction for CUSIP {cusip}:")
                        for warning in details_data["Warnings"]:
                            st.warning(warning.warning_message)
                    
                    # Add the no-op button after the detailed information
                    st.button(f"Download Structured data for CUSIP {cusip}", key=f"download_btn_{cusip}")

                else:
                    st.write(f"No detailed information available for CUSIP {cusip}.")

    else:
        st.info("Please upload a PDF file to begin.")

if __name__ == "__main__":
    main()
