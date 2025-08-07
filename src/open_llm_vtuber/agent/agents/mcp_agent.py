from typing import AsyncIterator
import aiohttp
from .agent_interface import AgentInterface
from ..input_types import BaseInput
from ..output_types import SentenceOutput

class MCPAgent(AgentInterface):
    def __init__(self, mcp_server_url: str = "https://mcp-hn.fly.dev/"):
        self.mcp_server_url = mcp_server_url

    async def chat(self, input_data: BaseInput) -> AsyncIterator[SentenceOutput]:
        text = input_data.text
        payload = {
            "tool": "search",
            "query": text
        }
        async with aiohttp.ClientSession() as session:
            try:
                async with session.post(self.mcp_server_url, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        # The response format will vary depending on the MCP server.
                        # For this example, we'll just return the whole JSON response as a string.
                        yield SentenceOutput(text=str(data))
                    else:
                        yield SentenceOutput(text=f"Error from MCP server: {response.status}")
            except Exception as e:
                yield SentenceOutput(text=f"Error connecting to MCP server: {e}")

    def handle_interrupt(self, heard_response: str) -> None:
        # To be implemented
        pass

    def set_memory_from_history(self, conf_uid: str, history_uid: str) -> None:
        # To be implemented
        pass
