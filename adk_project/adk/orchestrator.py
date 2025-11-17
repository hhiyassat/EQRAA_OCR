import asyncio
import logging
import re
import uuid
from typing import List, Dict, Any, Optional

from google.adk.agents import ParallelAgent, BaseAgent
from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part

from .agent import Agent
from .state import StateManager
from .tools import ToolRegistry

logger = logging.getLogger(__name__)

class ADKCompatibleAgent(BaseAgent):
    model_config = {"extra": "allow"}
    
    def __init__(self, name: str, agent: Agent, context: Any, kwargs: Dict[str, Any]):
        super().__init__(name=name, description="")
        object.__setattr__(self, 'agent', agent)
        object.__setattr__(self, 'context', context)
        object.__setattr__(self, 'kwargs', kwargs)
    
    def run(self, *args, **kwargs) -> Any:
        return self.agent.run(self.context, **self.kwargs)
    
    async def run_async(self, parent_context):
        result = self.agent.run(self.context, **self.kwargs)
        yield Event(
            author=self.name,
            content=Content(role="assistant", parts=[Part(text="completed")]),
            custom_metadata={"output": result}
        )

class MultiAgentOrchestrator:
    
    def __init__(
        self, 
        agents: Dict[str, Agent],
        state_manager: Optional[StateManager] = None,
        tools: Optional[ToolRegistry] = None
    ):
        self.agents = agents
        self.state_manager = state_manager or StateManager()
        self.tools = tools or ToolRegistry()
        self.runner_app_name = "ExtractionApp"
        self.runner_user_id = "extraction_user"
        
        for agent in self.agents.values():
            agent.state_manager = self.state_manager
            agent.tools = self.tools
        
        logger.info(f"[ADK Orchestrator] Initialized with {len(agents)} agents: {list(agents.keys())}")

    @staticmethod
    def _sanitize_agent_identifier(name: str, used_names: set[str]) -> str:
        normalized = re.sub(r"[^0-9a-zA-Z_]", "_", name)
        normalized = re.sub(r"__+", "_", normalized).strip("_")
        if not normalized:
            normalized = "agent"
        if not (normalized[0].isalpha() or normalized[0] == "_"):
            normalized = f"agent_{normalized}"
        candidate = normalized
        idx = 1
        while candidate in used_names:
            candidate = f"{normalized}_{idx}"
            idx += 1
        used_names.add(candidate)
        return candidate

    def get_agent(self, name: str) -> Optional[Agent]:
        return self.agents.get(name)
    
    def run_agent(self, agent_name: str, context: Any, **kwargs) -> Any:
        agent = self.get_agent(agent_name)
        if not agent:
            raise ValueError(f"Agent '{agent_name}' not found")
        
        return agent.run(context, **kwargs)
    
    def run_parallel(
        self, 
        agent_tasks: Dict[str, tuple]
    ) -> Dict[str, Any]:
        if not agent_tasks:
            return {}
        
        if len(agent_tasks) == 1:
            agent_name, (context, kwargs) = next(iter(agent_tasks.items()))
            return {agent_name: self.run_agent(agent_name, context, **kwargs)}
        
        adk_sub_agents = []
        agent_names = []
        used_names: set[str] = set()
        
        for agent_name, (context, kwargs) in agent_tasks.items():
            base_agent = self.get_agent(agent_name)
            if not base_agent:
                logger.error(f"Agent '{agent_name}' not found")
                continue
            
            adk_name = self._sanitize_agent_identifier(f"{agent_name}_task", used_names)
            adk_agent = ADKCompatibleAgent(
                name=adk_name,
                agent=base_agent,
                context=context,
                kwargs=kwargs
            )
            adk_sub_agents.append(adk_agent)
            agent_names.append(agent_name)
        
        if not adk_sub_agents:
            return {}
        
        parallel_agent = ParallelAgent(
            name="ParallelExecution",
            sub_agents=adk_sub_agents
        )
        
        name_map = {agent.name: original for agent, original in zip(adk_sub_agents, agent_names)}
        async_results = asyncio.run(
            self._execute_runner(parallel_agent, "execute parallel agents", name_map)
        )
        results = {}
        for agent_name in agent_names:
            output = async_results.get(agent_name)
            if agent_name in async_results:
                results[agent_name] = output
            else:
                results[agent_name] = None
                logger.warning(f"Agent '{agent_name}' - no result from ParallelAgent")
        
        return results
    
    def run_parallel_pages(
        self,
        agent_name: str,
        page_tasks: List[tuple]
    ) -> List[Any]:
        if not page_tasks:
            return []
        
        batch_result = self.run_parallel_pages_batch({agent_name: page_tasks})
        return batch_result.get(agent_name, [None] * len(page_tasks))

    def run_parallel_pages_batch(
        self,
        agent_page_tasks: Dict[str, List[tuple]]
    ) -> Dict[str, List[Any]]:
        if not agent_page_tasks:
            return {}
        
        adk_sub_agents = []
        name_map: Dict[str, tuple] = {}
        agent_lengths: Dict[str, int] = {}
        used_names: set[str] = set()
        
        for agent_name, page_tasks in agent_page_tasks.items():
            if not page_tasks:
                continue
            base_agent = self.get_agent(agent_name)
            if not base_agent:
                logger.error(f"Agent '{agent_name}' not found")
                continue
            agent_lengths[agent_name] = len(page_tasks)
            for idx, (context, kwargs) in enumerate(page_tasks):
                sub_agent_name = self._sanitize_agent_identifier(
                    f"{agent_name}_page_{idx}", used_names
                )
                adk_agent = ADKCompatibleAgent(
                    name=sub_agent_name,
                    agent=base_agent,
                    context=context,
                    kwargs=kwargs
                )
                adk_sub_agents.append(adk_agent)
                name_map[sub_agent_name] = (agent_name, idx)
        
        if not adk_sub_agents:
            return {name: [None] * len(tasks) for name, tasks in agent_page_tasks.items()}
        
        parallel_agent = ParallelAgent(
            name="ParallelPagesExecution",
            sub_agents=adk_sub_agents
        )
        
        async_results = asyncio.run(
            self._execute_runner(parallel_agent, "execute parallel pages", name_map)
        )
        
        results: Dict[str, List[Any]] = {
            agent_name: [None] * length for agent_name, length in agent_lengths.items()
        }
        for normalized_name, output in async_results.items():
            if not isinstance(normalized_name, tuple) or len(normalized_name) != 2:
                continue
            agent_name, idx = normalized_name
            if agent_name in results and 0 <= idx < len(results[agent_name]):
                results[agent_name][idx] = output
            else:
                logger.warning(f"Unexpected result mapping for agent '{agent_name}' index {idx}")
        
        return results

    async def _execute_runner(
        self,
        parallel_agent: ParallelAgent,
        prompt_text: str,
        name_map: Dict[str, Any]
    ) -> Dict[Any, Any]:
        runner = InMemoryRunner(agent=parallel_agent, app_name=self.runner_app_name)
        content = Content(role="user", parts=[Part(text=prompt_text)])
        session = await runner.session_service.create_session(
            app_name=runner.app_name,
            user_id=self.runner_user_id,
            session_id=f"{self.runner_user_id}_{uuid.uuid4().hex[:8]}"
        )
        agent_results: Dict[str, Any] = {}
        async for event in runner.run_async(
            user_id=self.runner_user_id,
            session_id=session.id,
            new_message=content
        ):
            agent_name = event.author
            if not agent_name or agent_name not in name_map:
                continue
            output = (event.custom_metadata or {}).get("output") if event.custom_metadata else None
            normalized_name = name_map[agent_name]
            agent_results[normalized_name] = output
        return agent_results
