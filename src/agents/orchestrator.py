import asyncio
import httpx
import json
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from src.agents.nodes.fundamental_agent import FundamentalAgent, Fundamental_metrics   
from src.agents.nodes.fii_dii_agent import FII_DII_ExtractorAgent
from src.agents.nodes.concall_agent import ConcallAgent
from src.database.db import SessionLocal, engine, Base
from src.schema.db_schema import GeneralQuery
from src.config import Config
from src.retry import with_retry
from log import setup_logger

import redis.asyncio as aioredis
from src.cache import cache_get, cache_set
from src.memory import LongTermMemory

logger = setup_logger()

# 1. Added ltm_context to the OrchestratorState
class OrchestratorState(TypedDict, total=False):
    agent_name: Optional[str]
    id: Optional[int]
    ticker: Optional[str]
    input_query: Optional[str]
    category: Optional[str]
    status: Optional[str]
    output_query: Optional[str]
    ltm_context: Optional[str] 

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
    def __init__(self):
        self.config = Config()
        self.redis_client = aioredis.from_url("redis://localhost:6379", decode_responses=True)

    async def fetch_database_records(self, state: OrchestratorState) -> dict:
        db = SessionLocal() 
        try:
            records = db.query(GeneralQuery).all()
            logger.info(f"Total records found: {len(records)}")
            
            for row in records:
                if row.status == "pending":
                    logger.info(f"Processing tracking entry: WO-{row.id} | Stock: {row.stock}")
                    
                    return {
                        "id": row.id, 
                        "ticker": row.stock, 
                        "input_query": row.input_query, 
                        "category": getattr(row, 'category', 'general'), 
                        "status": row.status
                    }
            
            return {"status": "completed"}
            
        except Exception as e:
            logger.error(f"An error occurred while fetching data: {e}")
            return {"status": "error"}
        finally:
            db.close()

    async def check_cache_node(self, state: OrchestratorState) -> dict:
        input_query = state.get("input_query")
        if not input_query:
            return {"status": "routing_required"}
            
        logger.info(f"Checking semantic cache for: {input_query}")
        cached_output = await cache_get(self.redis_client, self.config, input_query)
        
        if cached_output:
            logger.info("Cache hit! Bypassing agents.")
            return {
                "agent_name": "CacheMemory",
                "output_query": cached_output,
                "status": "completed"
            }
            
        logger.info("Cache miss. Proceeding to fetch LTM and route to agents.")
        return {"status": "routing_required"}

    # --- LTM Nodes ---
    async def fetch_ltm_node(self, state: OrchestratorState) -> dict:
        input_query = state.get("input_query")  # Assuming the ticker is derived from the input query
        if not input_query:
            return {"ltm_context": ""}
            
        db = SessionLocal()
        try:
            records = db.query(LongTermMemory).filter(
                LongTermMemory.namespace == f"stock_history:{input_query}"
            ).order_by(LongTermMemory.updated_at.desc()).limit(3).all()
            
            ltm_context = "\n".join([json.dumps(r.memory_data) for r in records])
            if ltm_context:
                logger.info(f"Retrieved LTM context for {input_query}")
                
            return {"ltm_context": ltm_context}
        except Exception as e:
            logger.error(f"LTM fetch error: {e}")
            return {"ltm_context": ""}
        finally:
            db.close()

    async def save_ltm_node(self, state: OrchestratorState) -> dict:
        ticker = state.get("ticker")
        input_query = state.get("input_query")
        output_query = state.get("output_query")
        status = state.get("status")
        
        if status == "completed" and input_query and output_query:
            db = SessionLocal()
            try:
                logger.info(f"Saving new LTM insights for {ticker}")
                new_memory = LongTermMemory(
                    user_id=state.get("id", 0),
                    namespace=f"stock_history:{input_query}",
                    memory_data={"analysis": output_query}
                )
                db.add(new_memory)
                db.commit()
            except Exception as e:
                logger.error(f"LTM save error: {e}")
            finally:
                db.close()
        return {"status": "completed"}

    # --- Agents ---
    async def fundamental_agent(self, state: OrchestratorState) -> dict:
        funda = Fundamental_metrics()
        stock = state.get("ticker")
        report = funda.evaluate_stock(stock)
        logger.info(f"Fundamental Analysis for {stock} completed.")
        
        return {
            "agent_name": "Fundamental Agent",
            "status": "completed",
            "output_query": await _tz_call(
                self.config,
                "fundamental_analysis",
                f"Previous Context:\n{state.get('ltm_context', '')}\n\nAnalyze the following fundamental metrics for {stock} and provide a structured financial summary:\n\n{report.metrics}"
            )
        }

    async def fii_dii_agent(self, state: OrchestratorState) -> dict:
        ticker = state.get("ticker")
        fii_dii_agent = FII_DII_ExtractorAgent(ticker)
        report = fii_dii_agent.extract_fii_dii_data()
        
        return {
            "agent_name": "FII/DII Agent",
            "status": "completed",
            "output_query": await _tz_call(
                self.config,
                "fii_dii_analysis",
                f"Previous Context:\n{state.get('ltm_context', '')}\n\nAnalyze the latest FII and DII institutional flow data for {ticker}. Explain the market sentiment and potential price impact.\n\nRaw Data:\n{report.metrics}"
            )
        }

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
        summary = await self.summarize_agent([state.get("input_query", "")])
        return {"output_query": summary}

    async def concall_node(self, state: OrchestratorState) -> dict:
        if not state.get("output_query"):
            summary_state = await self.summarize_node(state)
            state["output_query"] = summary_state["output_query"]
            
        report = await self.writer_agent(
            "Conference call on indian stock company",
            [state.get("output_query", "")],
            state.get("ltm_context", ""), # Passing the fetched LTM context
        )
        return {"agent_name": "WriterAgent", "output_query": report, "status": "completed"}

    async def save_to_cache_node(self, state: OrchestratorState) -> dict:
        input_query = state.get("input_query")
        output_query = state.get("output_query")
        status = state.get("status")
        
        if status == "completed" and input_query and output_query:
            logger.info("Saving new response to semantic cache.")
            await cache_set(
                redis=self.redis_client, 
                config=self.config, 
                query=input_query, 
                result=output_query
            )
            
        return {"status": "completed"}

    # --- Routing Logic ---
    def route_after_cache(self, state: OrchestratorState) -> str:
        # If the cache fulfilled the request, skip everything
        if state.get("status") == "completed":
            return END
        return "fetch_ltm_node"

    def route_to_agent(self, state: OrchestratorState) -> str:
        category = state.get("category", "").lower()
        if "fundamental" in category:
            return "fundamental"
        elif "fii" in category or "dii" in category:
            return "fii"
        elif "concall" in category:
            return "concall"
        else:
            logger.warning("No suitable agent found for the given query.")
            return END
        

async def build_async_graph():
    # Setup Postgres connection pool for Short Term Memory (STM)
    DB_URI = "postgresql://user:password@localhost:5432/my_database"
    connection_pool = AsyncConnectionPool(
        conninfo=DB_URI,
        max_size=20,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    
    checkpointer = AsyncPostgresSaver(connection_pool)
    await checkpointer.setup()

    orchestrator = Orchestrator()
    workflow = StateGraph(OrchestratorState)
    
    # 1. Add all nodes
    workflow.add_node("fetch_database_records", orchestrator.fetch_database_records)
    workflow.add_node("check_cache_node", orchestrator.check_cache_node)
    workflow.add_node("fetch_ltm_node", orchestrator.fetch_ltm_node)
    workflow.add_node("Fundamental Agent", orchestrator.fundamental_agent)
    workflow.add_node("FII/DII Agent", orchestrator.fii_dii_agent)
    workflow.add_node("concall", orchestrator.concall_node)
    workflow.add_node("Save to Cache", orchestrator.save_to_cache_node)
    workflow.add_node("Save to LTM", orchestrator.save_ltm_node)

    # 2. Graph execution flow
    workflow.add_edge(START, "fetch_database_records")
    workflow.add_edge("fetch_database_records", "check_cache_node")
    
    # 3. Route based on Cache Hit/Miss
    workflow.add_conditional_edges(
        "check_cache_node", 
        orchestrator.route_after_cache, 
        {
            END: END,
            "fetch_ltm_node": "fetch_ltm_node"
        }
    )
    
    # 4. Route to specific agent after retrieving LTM
    workflow.add_conditional_edges(
        "fetch_ltm_node",
        orchestrator.route_to_agent,
        {
            "fundamental": "Fundamental Agent",
            "fii": "FII/DII Agent",
            "concall": "concall",
            END: END,
        }
    )
    
    # 5. Connect agents to the memory saving sequence
    for agent in ["Fundamental Agent", "FII/DII Agent", "concall"]:
        workflow.add_edge(agent, "Save to Cache")
        
    workflow.add_edge("Save to Cache", "Save to LTM")
    workflow.add_edge("Save to LTM", END)

    # Compile with the checkpointer to enable STM
    return workflow.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    async def run_workflow():
        app = await build_async_graph()
        
        # The thread_id configuration manages the LangGraph Short-Term Memory
        config = {"configurable": {"thread_id": "session_alpha_123"}}
        await app.ainvoke({"status": "init"}, config=config)
        
    asyncio.run(run_workflow())



