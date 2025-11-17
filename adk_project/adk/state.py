from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class AgentState:
    agent_name: str
    input_context: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    success: bool = True
    error: Optional[str] = None

class StateManager:
    
    def __init__(self):
        self.global_state: Dict[str, Any] = {}
        self.agent_states: Dict[str, list] = {}
        self.execution_history: list = []
    
    def set_global(self, key: str, value: Any):
        self.global_state[key] = value
    
    def get_global(self, key: str, default: Any = None) -> Any:
        return self.global_state.get(key, default)
    
    def update_global(self, updates: Dict[str, Any]):
        self.global_state.update(updates)
    
    def record_agent_execution(
        self,
        agent_name: str,
        input_context: Dict[str, Any],
        output: Any,
        success: bool = True,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        state = AgentState(
            agent_name=agent_name,
            input_context=input_context,
            output=output,
            success=success,
            error=error,
            metadata=metadata or {}
        )
        
        if agent_name not in self.agent_states:
            self.agent_states[agent_name] = []
        self.agent_states[agent_name].append(state)
        self.execution_history.append(state)
    
    def get_agent_history(self, agent_name: str) -> list:
        return self.agent_states.get(agent_name, [])
    
    def get_last_output(self, agent_name: str) -> Optional[Any]:
        history = self.get_agent_history(agent_name)
        if history:
            return history[-1].output
        return None
    
    def clear(self):
        self.global_state.clear()
        self.agent_states.clear()
        self.execution_history.clear()
    
    def get_summary(self) -> Dict[str, Any]:
        return {
            "global_keys": list(self.global_state.keys()),
            "agents": list(self.agent_states.keys()),
            "total_executions": len(self.execution_history),
            "successful_executions": sum(1 for s in self.execution_history if s.success),
            "failed_executions": sum(1 for s in self.execution_history if not s.success),
        }
