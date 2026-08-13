import os
import glob
import pandas as pd
import torch
from dotenv import load_dotenv
import yfinance as yf
from pprint import pprint        
import glob
import re,json
import sys
from paths import *

from langchain_core.documents import Document
from langchain_community.document_loaders import DataFrameLoader
from langchain_chroma import Chroma  # Updated import for Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains.question_answering import load_qa_chain
from log import setup_logger

# to save logs locally
logger=setup_logger(LOG_DIR)

# Defining the new path for ChromaDB (Add this to your paths.py ideally)
DB_CHROMA_PATH = "./db_store/chroma_db"

#Fetching fundamentals from yfinance
def stocks_fundamentals(ticker_symbol):
    try:
        # Create the directory if it doesn't already exist
        #os.makedirs(output_dir, exist_ok=True)
        #print(f"Reports will be saved in: {os.path.abspath(output_dir)}\n")

        # ---  Fetching Data from yfinance---
        ticker = yf.Ticker(ticker_symbol)
        info_data = ticker.info
        logger.info(f"--- Full .info Dictionary for {ticker_symbol} ---Info data has created")
        

        # Convert the dictionary to a pandas Series for a clean save
        info_series = pd.Series(info_data, name='Value')
        info_series.index.name = 'Metric'
        info_df=pd.DataFrame(info_series)
        info_df["stocks"]=ticker_symbol.split('.')[0]
        logger.info(info_df.head(2))


        # ---Save ALL Financial Statements---
        logger.info("\n--- Fetching All Financial info Successful---")
        return info_df

    except Exception as e:
        logger.error("Error in fundamental fetching data",e)

# RAG pipeline building
def rag_pipeline():
    df_info = [] 
    
    try:
        logger.info("Fetching Stock Tickers from Input JSON file")
        #stocks_df = pd.read_csv("stocks.csv") 
        with open(STOCK_LIST) as json_file:
            stocks_list=json.load(json_file)
            stocks_all=stocks_list.get("NSE_Stocks")       
        docs_info = []
        stocks_df = [stock_all.get("ticker") for stock_all in stocks_all ]

        #  Fetching and Accumulate Data
        for row in stocks_df:
            ticker = row + ".NS"
            #print(ticker)
            df_info=stocks_fundamentals(ticker)
            
            # only concat if we actually found files
            if isinstance(df_info, pd.DataFrame) and not df_info.empty:
                docs_info.append(df_info)

        combined_info = pd.concat(docs_info, ignore_index=False)
        combined_info = combined_info.reset_index(drop=False)
        #combined_info.to_csv(FIN_DATA)
        logger.info(f"Fundamentals Data saved of given Stocks for ***RAG Creation*** in dir {FIN_DATA} ")


        # combine relevant fields into a single text chunk from the structured data file CSV 
        documents_info = []
        for idx, row in combined_info.iterrows():
            # Building metadata dynamically from all columns
            metric = row["Metric"]
            stock = row["stocks"]
            values = str(row["Value"])
            # Format the row into a readable chunk
            content = f"{metric} for {stock}: " + ", ".join( [f"{metric} = {values}"])
            # Create a Document with metadata
            doc = Document(
                page_content=content,
                metadata={"stock": stock, "metric": metric}
            )
            documents_info.append(doc)
        logger.info("Content and MetaData Created for RAG Creation") 

        return documents_info

    except Exception as e:    
        exc_type, exc_obj, exc_tb = sys.exc_info()
        logger.error(f"Error in RAG Cretation {e},Line number:, {exc_tb.tb_lineno}" )

# Building RAG data Vector Chroma
def build_rag_database():
    """
    Building the Chroma vector database from the loaded financial data.
    """
    documents = rag_pipeline()

    #  Split Text into Chunks
    logger.info(f"[RAG] Splitting text into chunks ....")
    text_splitter = CharacterTextSplitter(
        chunk_size=200,  # Smaller chunks for financial data precision
        chunk_overlap=20
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"[RAG] Created of {len(chunks)} chunks.")

    # Now Creating Embeddings & Vector Store
    logger.info(f"[RAG] Creating Embeddings ({EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    logger.info("[RAG] Building Chroma Index...")
    
    # Updated ChromaDB implementation
    # persist_directory automatically saves the DB to disk, replacing db.save_local()
    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory=DB_CHROMA_PATH
    )
    
    logger.info(f"[Success] Database saved to {DB_CHROMA_PATH}")


if __name__ == "__main__":

    try:
        build_rag_database()
        logger.info("--------RAG DataBase Chroma has been Created Successfully--------")    

    except FileNotFoundError:
        logger.error("Error: 'stocks.csv' not found. Creating a dummy list for testing.")