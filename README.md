# ⚠️ LICENSE NOTICE

**This code is for viewing and portfolio demonstration purposes only.**

Copyright (c) 2025 Gil Shulman. All Rights Reserved.

You may NOT use, copy, modify, or distribute this code without explicit written permission.
See LICENSE file for full terms.

---

# LangChain RAG Pipeline

Multi-provider LLM document intelligence system for extracting structured data from PDF documents.

---

# Installation

This repo uses Poetry as a package manager, which makes installation and virtual environment managing very simple to get started, simply:

1. poetry install
2. poetry shell

# Running

## go.py

go.py is a working/scratchpad file. At the moment, it typically oscillates between single-shot execution of individual PDFs for debugging purposes, and a loop of processing all Official Statements (primarily as a way of finding crashes/edge cases.) Executing it involves editing the file to get it in the mode you want followed by 

1. python go.py

## streamlit_app.py

streamlit_app is the the web app that currently allows you to upload an official statement and see its processed structured values.  As it is a streamlit app, you have to execute it via streamlit, ala:

1. streamlit run streamlit_app.py

# Other Important Files

.env - All code here expects environment variables (or a .env file) with any LLM keys that you want, using their common environment variable names, e.g. OPENAI_API_KEY, GOOGLE_API_KEY, etc. For security reasons, those are not checked into the repo.

service_account_credentials.json - this is a file expected by the gcloud specific code that provides a service account. The service account provided must have gcloud object storage credentials only at present.

must_have_description.md is a central location for documenting all of the must-have fields for downstream models. It uses short, human readable descriptions that summarize the meaning of each field. It can be thought of as the source for later, derived LLM instructions for each of the field.  The intention is that must_have_description.md should be a fairly static, evergreen file, but that other LLM instruction files (e.g. go.py, municipal_bond_issue_information_model.py, etc) will evolve to pair well with individual LLMs.
