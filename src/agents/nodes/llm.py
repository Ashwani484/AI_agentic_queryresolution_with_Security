from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent as create_react_agent
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq


load_dotenv()
import logging
logging.basicConfig(level=logging.INFO)
chat_history=[]

#meta-llama/llama-4-scout-17b-16e-instruct
# Initialize Ollama LLM instance
def init_llm(llm):
    try:
        if llm=="openAI":
            llm_instance=ChatOpenAI(
                model="gpt-5.1-2025-11-13", max_tokens=1000
                )
            
            return llm_instance
        if llm=="grok":
            llm_instance = ChatGroq(
                model="openai/gpt-oss-120b", 
                api_key=os.getenv("GROQ_API_KEY"),
                max_tokens=1000, 
                temperature=0.5 # Lower temperature is better for factual RAG responses
            )
            return llm_instance
        if llm=="llama":
            llm_instance = ChatGroq(
                model="meta-llama/llama-4-scout-17b-16e-instruct", 
                api_key=os.getenv("GROQ_API_KEY"),
                max_tokens=1000, 
                temperature=0.5 # Lower temperature is better for factual RAG responses
            )
            return llm_instance
    except Exception as e:
        print("Error in loading llm")
        return None

# Function to generate explanation from RAG response
def llm_explanation(llm_instance,stock_name,user_query, technical_agent_signal, fundamental_agent_metrics, fii_dii_agent_data):

    prompt = f"""
    User asked: {user_query}
    Stocke Name: {stock_name}
    Based on the above query, perform the following steps:

    TASK:
    1. From the Technical Agent {technical_agent_signal} identify the technical signal (BUY/WAIT) based on close near to the R4 or S4
    2. From the Fundamental Agent {fundamental_agent_metrics}, identify key fundamental metrics like ROE, ROCE, Debt to Equity, etc. and their values and Generate a summary of the fundamental health of the stock.
    3. From the FII/DII Data {fii_dii_agent_data}:, identify the recent trend in FII/DII shareholding and ROCE and summarize it.
    4. Based on the above information, generate a final decision (BUY/WAIT) and a concise reasoning (in 2-3 sentences) for the decision. The reasoning should weigh the technical signal, fundamental health, and FII/DII trends appropriately.
    5. Generate final output response short response for Stocke Name: {stock_name}
    """

    try:
        #agent=llm_instance.bind_tools(tool)
        agent=create_react_agent(llm_instance)

        response = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        #logging.info(f"LLM response: {response}")
        return response["messages"][-1].content
    except Exception as e:
        return f"Error generating LLM response: {e}"
    

# ==========================================
# Execution Block
# ==========================================
if __name__ == "__main__":
    # Step 3: Generate explanation
    llm = init_llm("grok")
    user_query="tell me about Agentic AI"
    if llm:
        llm_response = llm_explanation(llm, user_query)
        print(llm_response)



