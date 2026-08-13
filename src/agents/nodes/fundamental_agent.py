import os
import re
import json
import pandas as pd
import torch
from langchain_chroma import Chroma
from dataclasses import dataclass
from dataclasses import asdict

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline

#import config
from langchain_ollama import ChatOllama
from typing import TypedDict
from llm import init_llm

#for saving logs in local dir
from paths import *
from log import setup_logger
logger=setup_logger(LOG_DIR)


llm=init_llm("grok")

# --- Data Structures ---
@dataclass
class FundamentalAgent:
    agent_name: str
    ticker: str      
    metrics: dict 

DB_CHROMA_PATH = "./db_store/chroma_db"

#loading RAG DB
def load_rag_db():
    logger.info(f"Loading RAG DB.......*Chroma*")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
                                       model_kwargs={'device': 'cpu'})
    try:
        if os.path.exists(DB_CHROMA_PATH):
            return Chroma(persist_directory=DB_CHROMA_PATH, embedding_function=embeddings)
        else:
            logger.info("Vector DB not found at path. Ensure you built the FAISS index.")
            return None
    except Exception as e:
        logger.error(f"Error loading DB: {e}")
        return None



# --- Metric extraction from RAG ---
def get_metric_from_rag(db, ticker, metric_name):
    """
    Queries RAG for a specific metric and extracts the float value from the most similar chunk.
    """
    query = f"{metric_name} for {ticker}"
    results = db.similarity_search(query, k=1)
    
    if not results:
        logger.info("Empty similarity_search")
        return None

    text = results[0].page_content
    # patterns Searching like "= 12.5", ": 12.5", "is 12.5"
    match = re.search(r"[=:]\s*(-?\d+(?:\.\d+)?)", text)
    if match:
        try:
            logger.info("Fetching Metrics using similarity_search")
            return float(match.group(1))
        except Exception:
            return None
    return None



    

# -------- Fundamental Agent ----------------------
class Fundamental_metrics:
    def __init__(self):
        self.agent_name="FundamentalAgent"
        self.llm = llm
        self.db = load_rag_db()
    
        
        self.checklist = {
            "Valuation_trailing (P/E)": {
                "key": "trailingPE",
                
            },
            "Valuation_forward (P/E)": {
                "key": "forwardPE",
                
            },
            "Debt to Equity": {
                "key": "debtToEquity",
                
            },
            "Promoter Holding": {
                "key": "heldPercentInsiders",
                
            },
            "ROE": {
                "key": "returnOnEquity",

            },
            "Operation Margins": {
                "key": "operatingMargins",  

            },
            
            "Profit Margins": {
                "key": "profitMargins",

            },
            "Earnings Quarterly Growth": {
                "key": "earningsQuarterlyGrowth",

            }
            
        }

    def evaluate_stock(self, ticker):
        try:
            logger.info(f"Analyzing Fundamentals for {ticker}...")


            # Extract raw values from RAG
            raw_results = {}
            for name, rule in self.checklist.items():
                val = get_metric_from_rag(self.db, ticker, rule["key"])
                raw_results[name] = val if val is not None else "Data Missing"

            # Maping to canonical schema metrics, converting decimals to percents where appropriate
            logger.info("Converting Fundamental Metries to percents where appropriate")
            metrics = {
                "Trailing_PE": raw_results.get("Valuation_trailing (P/E)") if isinstance(raw_results.get("Valuation_trailing (P/E)"), (int, float)) else None,
                "Forward_PE": raw_results.get("Valuation_forward (P/E)") if isinstance(raw_results.get("Valuation_forward (P/E)"), (int, float)) else None,
                "Debt_to_equity": (raw_results.get("Debt to Equity")/100) if isinstance(raw_results.get("Debt to Equity"), (int, float)) else None,
                "promoter_holding": (raw_results.get("Promoter Holding") * 100.0) if isinstance(raw_results.get("Promoter Holding"), (int, float)) else None,
                "Operation Margins": (raw_results.get("Operation Margins") * 100.0) if isinstance(raw_results.get("Operation Margins"), (int, float)) else None,
                "ROE": (raw_results.get("ROE") * 100.0) if isinstance(raw_results.get("ROE"), (int, float)) else None,
                # Extra metrics retained for completeness (not part of BUY/HOLD/SELL core rule but useful)
                
                "Profit_Margins": (raw_results.get("Profit Margins") * 100.0) if isinstance(raw_results.get("Profit Margins"), (int, float)) else None,
                "Earnings_Quarterly_Growth": (raw_results.get("Earnings Quarterly Growth") * 100.0) if isinstance(raw_results.get("Earnings Quarterly Growth"), (int, float)) else None,
                
            }

            logger.info("Track missing schema-relevant metrics")
            missing = []

            

            # Generating brief narrative via SLM
            logger.info(f"Generating brief narrative via SLM : ")
            ticker=ticker.split(".")[0]
            
            logger.info("Report Summary returned to *Fundamental Agent* ")
            return FundamentalAgent(agent_name=self.agent_name,
                                    ticker=ticker, 
                                    metrics=metrics )
        except Exception as e:
            logger.error(f"Error evaluating fundamentals for {ticker}: {e}")
            return FundamentalAgent(agent_name=self.agent_name, ticker=ticker, metrics={})

# --- Execution ---
if __name__ == "__main__":
    agent = Fundamental_metrics()

    stock = "COFORGE"
    report = agent.evaluate_stock(stock)
    print(report.metrics)
    
    #print(f"Fundamental Analysis for {stock}:")
    #print(asdict(report))


