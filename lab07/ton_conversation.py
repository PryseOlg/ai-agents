import json
from asyncio import to_thread

from langchain_core.runnables import RunnableLambda
from lfx.custom import Component
from lfx.io import MessageInput, Output
from lfx.schema.message import Message

from lab06.runtime import answer


class TonConversation(Component):
    display_name = "TON Dialogue + RAG + Profile"
    description = "Диалог ЛР 6 с трассировкой LangGraph и LangChain через Langflow."
    icon = "BookOpen"
    name = "TonConversation"
    inputs = [MessageInput(name="message", display_name="Message", required=True)]
    outputs = [Output(name="response", display_name="Answer", method="respond")]

    async def respond(self) -> Message:
        session = self.message.session_id or self.graph.session_id
        turn = RunnableLambda(lambda text: answer(text, session))
        text, search = await to_thread(
            turn.invoke, self.message.text,
            {"callbacks": self.get_langchain_callbacks(), "run_name": "TON turn"},
        )
        if search:
            self.log(json.dumps(search, ensure_ascii=False), "RAG")
        return Message(text=text, session_id=session)
