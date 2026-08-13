import os
import json
import pandas as pd
from typing import Optional
from dotenv import load_dotenv


from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.tools import tool



from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.messages import RemoveMessage
from langchain.agents.middleware import before_model

from typing import Any

from log import setup_logger
from paths import *
from llm import init_llm


load_dotenv()


# ==========================================

# LangChain Imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langgraph.store.memory import InMemoryStore
from langchain_classic.storage import InMemoryStore
from langchain_classic.retrievers import ParentDocumentRetriever

load_dotenv()

# ==========================================
# 1. Configuration & Role Mapping
# ==========================================
# Map user-friendly roles to exact speaker names per company
ROLE_MAPPING = {
    "BEL": {
        "cfo": "Damodar Bhattad",
        "cmd": "Manoj Jain",
        "chairman": "Manoj Jain"
    },
    "HAL": {
        "cfo": "Barenya Senapati",
        "cmd": "D.K. Sunil",
        "chairman": "D.K. Sunil"
    },
    "TCS": {
        "cfo": "Samir Seksaria",
        "ceo": "K Krithivasan",
        "md": "K Krithivasan"
    }
}

# Global variables to hold our databases
df_structured = None
pdr_retriever = None  # Updated to hold the Parent Document Retriever

# ==========================================
# 2. Database Initialization (PDR + Pandas)
# ==========================================
class ConcallAgent:
    def __init__(self, json_filepath: str):
        self.json_filepath = json_filepath
        self.df_structured = None
        self.pdr_retriever = None
        
    def initialize_databases(self,json_filepath: str):
        """Loads the JSON data into a Pandas DataFrame and a Parent Document Retriever."""
        global df_structured, pdr_retriever
        
        with open(json_filepath, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Flatten the nested JSON structure
        flat_data = []
        for company_array in raw_data:
            for entry in company_array:
                if "speaker" in entry and "content" in entry and "company" in entry:
                    flat_data.append(entry)
                    
        # --- 1. Create the Structured Database (Pandas) ---
        df_structured = pd.DataFrame(flat_data)
        print("Structured database (DataFrame) initialized.")
        
        # --- 2. Create the Parent Document Retriever ---
        documents = []
        for item in flat_data:
            doc = Document(
                page_content=item["content"],
                metadata={
                    "speaker": item["speaker"],
                    "company": item["company"],
                    "page": item.get("page", 0)
                }
            )
            documents.append(doc)
            
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Setup Splitters
        # Child: Small for granular, precise matching
        child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        # Parent: Larger to keep the Q&A context together
        parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
        
        # Storage for Parent Documents
        # Note: Use LocalFileStore instead of InMemoryStore for persistent production storage
        store = InMemoryStore() 
        
        # Initialize FAISS for the Child Documents
        vectorstore = FAISS.from_texts(["initialization_placeholder"], embeddings)
        
        pdr_retriever = ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=store,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
        )
        
        print(f"Building Parent-Child relationships for {len(documents)} speaker turns...")
        pdr_retriever.add_documents(documents)
        print("Parent Document Retriever initialized successfully.")


    # ==========================================
    # 3. Agent Tools
    # ==========================================

    def list_unique_speakers(self,company: Optional[str] = None) -> str:
        """
        Use this tool ONLY when the user asks to list, count, or name the speakers 
        or participants in the conference calls.
        """
        global df_structured
        
        if company:
            company = company.upper()
            filtered_df = df_structured[df_structured['company'] == company]
            if filtered_df.empty:
                return f"No data found for company: {company}"
            speakers = filtered_df['speaker'].unique().tolist()
            return f"Speakers for {company}: {', '.join(speakers)}"
        else:
            result = []
            for comp, group in df_structured.groupby('company'):
                speakers = group['speaker'].unique().tolist()
                result.append(f"{comp}: {', '.join(speakers)}")
            return "\n".join(result)



    def search_concall_insights(self, query: str, company: Optional[str] = None, role: Optional[str] = None) -> str:
        """
        Use this tool when the user asks for specific information, guidance, plans, 
        or statements made during the conference calls.
        Args:
            query: The semantic search query (e.g., 'new guidance', 'EBITDA margins').
            company: The company ticker if mentioned (e.g., 'TCS', 'BEL', 'HAL').
            role: The role of the person if mentioned (e.g., 'cfo', 'ceo', 'cmd').
        """
        global pdr_retriever
        search_filter = {}
        
        if company:
            company = company.upper()
            search_filter["company"] = company
            
        # Map the role to the exact speaker name to ensure absolute precision
        if company and role:
            role = role.lower()
            company_roles = ROLE_MAPPING.get(company, {})
            exact_speaker_name = company_roles.get(role)
            
            if exact_speaker_name:
                search_filter["speaker"] = exact_speaker_name
                print(f"[Tool Log] Applied Strict Filter -> Company: {company}, Speaker: {exact_speaker_name}")
        
        # CRITICAL: Apply the metadata filter to the underlying child vectorstore
        # We increase 'k' because the filter will remove non-matching chunks AFTER retrieval in FAISS
        pdr_retriever.vectorstore.search_kwargs = {
            "k": 15, 
            "filter": search_filter if search_filter else None
        }
        
        # Invoke the Parent Document Retriever
        # It searches child chunks, but returns the full Parent Document context
        results = pdr_retriever.invoke(query)
        
        if not results:
            return "No relevant insights found in the database for this query."
            
        # Format the retrieved Parent Documents
        formatted_results = "\n\n".join(
            [f"[{doc.metadata.get('company', 'Unknown')} - {doc.metadata.get('speaker', 'Unknown')}]: {doc.page_content}" 
            for doc in results]
        )
        return formatted_results







# ==========================================
# 4. Agent Setup & Execution
# ==========================================
if __name__ == "__main__":
    # Ensure you point this to the path where you saved the uploaded JSON
    json_path = "knowledgebase/concall_structured.json" 
    initialize_databases(json_path)
    
        
    # --- Test Queries ---
    queries = [
        "what Kavish Parekh told as a speaker",
        "From which company he is belongs"
        
        
    ]
    
    for q in queries:
        print(f"\n==============================================")
        print(f"User Query: {q}")
        print(f"==============================================")
        response = llm_explanation(agent,q)
        #print(f"\nFINAL ANSWER:\n{response['output']}\n")
        print(response)

        