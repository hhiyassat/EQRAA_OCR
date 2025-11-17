from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import logging
import time
from .model import Model
from .tools import ToolRegistry
from .state import StateManager

logger = logging.getLogger(__name__)

class Agent(ABC):
    
    def __init__(
        self, 
        name: str, 
        model: Optional[Model], 
        instruction: Optional[str] = None,
        tools: Optional[ToolRegistry] = None,
        state_manager: Optional[StateManager] = None
    ):
        self.name = name
        self.model = model
        self.instruction = instruction
        self.tools = tools or ToolRegistry()
        self.state_manager = state_manager or StateManager()
        self._initialized = True
        logger.info(f"Agent '{name}' initialized")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
    
    def cleanup(self):
        if hasattr(self, '_initialized'):
            logger.info(f"Agent '{self.name}' cleaned up")
            self._initialized = False
    
    @abstractmethod
    def run(self, context: Any, **kwargs) -> Any:
        pass

class LLMAgent(Agent):
    
    def __init__(
        self,
        name: str,
        model: Model,
        instruction: str,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        max_retries: int = 2,
        tools: Optional[ToolRegistry] = None,
        state_manager: Optional[StateManager] = None,
    ):
        if model is None:
            raise ValueError("LLMAgent requires a model instance")
        super().__init__(name, model, instruction, tools, state_manager)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
    
    def build_prompt(self, user_input: str, **kwargs) -> str:
        if self.instruction:
            return f"{self.instruction}\n\n{user_input}"
        return user_input
    
    def run(self, user_input: str, **kwargs) -> str:
        input_context = {"user_input": user_input, **kwargs}
        
        for attempt in range(self.max_retries + 1):
            try:
                prompt = self.build_prompt(user_input, **kwargs)
                
                max_tokens = kwargs.get('max_tokens', self.max_tokens)
                temperature = kwargs.get('temperature', self.temperature)
                
                response = self.model.generate(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **{k: v for k, v in kwargs.items() if k not in ['max_tokens', 'temperature']}
                )
                
                self.state_manager.record_agent_execution(
                    agent_name=self.name,
                    input_context=input_context,
                    output=response,
                    success=True
                )
                
                return response
                
            except Exception as e:
                error_msg = str(e)
                logger.warning(f"Agent '{self.name}' attempt {attempt + 1}/{self.max_retries + 1} failed: {error_msg}")
                
                if attempt == self.max_retries:

                    self.state_manager.record_agent_execution(
                        agent_name=self.name,
                        input_context=input_context,
                        output=None,
                        success=False,
                        error=error_msg
                    )
                    raise
                
                time.sleep(0.5 * (2 ** attempt))
        
        raise RuntimeError(f"Agent '{self.name}' failed after {self.max_retries + 1} attempts")
