from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
from langchain.schema import HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()


class LLMAgent:
    def __init__(
        self,
        mcp_address: dict,
    ):
        self.client = MultiServerMCPClient(mcp_address)
        self.agent = None
        self.memory = InMemorySaver()

    async def initialize(self, llm_model: str = "groq:openai/gpt-oss-20b"):
        tools = await self.client.get_tools()
        self.agent = create_react_agent(llm_model, tools, checkpointer=self.memory)

    async def invoke(self, prompts, thread_id: str = "default_thread"):
        if not self.agent:
            raise ValueError("Agent not initialized. Call 'initialize' first.")
        if isinstance(prompts, str):
            prompts = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant and you must answer in concise manner. Also if you have any tools to use, use them and consider their result as true.",
                },
                {"role": "user", "content": prompts},
            ]
        return await self.agent.ainvoke(
            {"messages": prompts}, config={"configurable": {"thread_id": thread_id}}
        )


if __name__ == "__main__":
    import asyncio

    async def main():
        llm_agent = LLMAgent({})
        await llm_agent.initialize()
        response = llm_agent.invoke("Hello, how are you?")
        print(response)

    asyncio.run(main())
