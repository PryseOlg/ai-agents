import json

from lfx.custom import Component
from lfx.io import MessageInput, Output
from lfx.schema.message import Message

from lab06.runtime import answer


class TonConversation(Component):
    display_name = "TON Dialogue + RAG + Profile"
    description = "Диалог ЛР 5, поиск по справочнику, анкета и долгосрочный JSON-профиль."
    icon = "BookOpen"
    name = "TonConversation"
    inputs = [MessageInput(name="message", display_name="Message", required=True)]
    outputs = [Output(name="response", display_name="Answer", method="respond")]

    async def respond(self) -> Message:
        from asyncio import to_thread

        session = self.message.session_id or self.graph.session_id
        text, search = await to_thread(answer, self.message.text, session)
        if search:
            self.log(json.dumps(search, ensure_ascii=False), "RAG")
        return Message(text=text, session_id=session)
