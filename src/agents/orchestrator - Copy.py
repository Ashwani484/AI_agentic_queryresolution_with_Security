import asyncio
import httpx
import logging
from typing import TypedDict
from langgraph.graph import StateGraph, END, START
from src.agents.nodes.fundamental_agent import FundamentalAgent , Fundamental_metrics   
from src.agents.nodes.fii_dii_agent import FII_DII_ExtractorAgent
from src.agents.nodes.concall_agent import ConcallAgent
from src.database.db import SessionLocal, engine, Base
from src.schema.db_schema import GeneralQuery
from src.config import Config
from src.retry import with_retry
from log import setup_logger

logger = setup_logger()

class OrchestratorState(TypedDict):
    agent_name: str
    id: int
    ticker: str
    input_query: str
    category:str
    status: str
    output_query: str





async def _tz_call(config: Config, function_name: str, message: str) -> str:
    return await with_retry(
        lambda: _tz_call_once(config, function_name, message),
        max_retries=config.llm_max_retries,
        delay=config.llm_retry_delay,
    )


async def _tz_call_once(config: Config, function_name: str, message: str) -> str:
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{config.tensorzero_url}/inference",
            json={
                "function_name": function_name,
                "input": {"messages": [{"role": "user", "content": message}]},
            },
        )
        response.raise_for_status()
        return response.json()["content"][0]["text"]


class Orchestrator:
    def __init__(self,):
        pass


    def fetch_database_records(self)-> dict:
        # Instantiate the session using the configured sessionmaker[cite: 5]
        db = SessionLocal() 
        
        try:
            # Query the database to fetch all records from the GeneralQuery table
            records = db.query(GeneralQuery).all()
            
            # Iterate through the results and print the details
            print(f"Total records found: {len(records)}")
            for row in records:
                if row.status=="pending":
                    print(f"ID: {row.id}  | Stock: {row.stock} | Query: {row.input_query}| Status: {row.status} ")
                
                    return OrchestratorState(id=row.id, stock=row.stock, input_query=row.input_query, category=row.category, status=row.status)
            
        except Exception as e:
            print(f"An error occurred while fetching data: {e}")
            
        finally:
            # Ensure the session is closed to free up connection resources
            db.close()
    
    
    async def fundamental_agent(self,state:OrchestratorState):

        funda = Fundamental_metrics()
        
        stock = state["ticker"]
        report = funda.evaluate_stock(stock)
        print(f"Fundamental Analysis for {stock}:")
        return OrchestratorState(
            agent_name=report.agent_name,
            id=state["id"],
            ticker=stock,
            input_query=state["input_query"],
            category=state["category"],
            status="completed",
            output_query=report.metrics
        )

    async def fii_dii_agent(self,state:OrchestratorState):
        ticker = state["ticker"]
        fii_dii_agent=FII_DII_ExtractorAgent(ticker)
        report=fii_dii_agent.extract_fii_dii_data()
        
        return OrchestratorState(
            agent_name=report.Agent_name,
            ticker=state["ticker"],
            input_query=state["input_query"],
            category=state["category"],
            status="completed",
            output_query=report.metrics
        )

    

    async def summarize_agent(self, search_results: list[str]) -> str:
        logger.info("SummarizeAgent: condensing search results")
        combined = "\n\n".join(search_results)
        return await _tz_call(
            self.config,
            "research_summarize",
            f"Summarize these research findings into clear, structured bullet points:\n\n{combined}",
        )


    async def writer_agent(self, topic: str, summaries: list[str], ltm_context: str) -> str:
        logger.info("WriterAgent: drafting report")
        combined = "\n\n".join(summaries)

        ltm_section = ""
        if ltm_context:
            ltm_section = (
                f"\n\nPREVIOUS RESEARCH ON A RELATED TOPIC (use this as reference — "
                f"build on it, correct outdated information, and highlight what has changed):\n"
                f"{ltm_context[:2000]}"
            )

        return await _tz_call(
            self.config,
            "report_write",
            f"Write a comprehensive, well-structured research report on: '{topic}'\n\n"
            f"Current research findings:\n{combined}"
            f"{ltm_section}\n\n"
            f"Include: Executive Summary, Key Findings, Analysis, and Conclusion.",
        )
    

    async def summarize_node(self, state: OrchestratorState) -> dict:
        summary = await self.summarize_agent(state["input_query"])
        return OrchestratorState(output_query=[summary])

    async def concall_node(self, state: OrchestratorState) -> dict:
        report = await self.writer_agent(
            "Conference call on indian stock company",
            state["output_query"],
            state["ticker"],
        )
        return OrchestratorState(agent_name="WriterAgent", output_query=report, status="completed")

    async def route_node(self, state: OrchestratorState) -> OrchestratorState:
        # Based on the input_query, decide which agent to invoke
        if "fundamental" in state["category"].lower() :
            return self.fundamental_agent()
        elif "fii" in state["category"].lower() or "dii" in state["category"].lower():
            return self.fii_dii_agent()
        elif "concall" in state["category"].lower():
            await self.summarize_node(state)
            return self.concall_node(state)
        
        else:
            print("No suitable agent found for the given query.")
            return None
        

def build_graph():
    orchestrator = Orchestrator()
    workflow = StateGraph(OrchestratorState)
    workflow.add_node("fetch_database_records", orchestrator.fetch_database_records)
    workflow.add_node("Fundamental Agent", orchestrator.fundamental_agent)
    workflow.add_node("FII/DII Agent", orchestrator.fii_dii_agent)
    workflow.add_node("concall", orchestrator.concall_node)

    workflow.add_edge(START, "fetch_database_records")
    workflow.add_conditional_edges("fetch_database_records", orchestrator.route_node, {
        "fundamental": "Fundamental Agent",
        "fii": "FII/DII Agent",
        "dii": "FII/DII Agent",
        "concall": "concall",
        END: END,
    })

    return workflow.compile()

if __name__ == "__main__":
    build_graph()
