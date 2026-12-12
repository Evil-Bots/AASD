import os
import json
import asyncio
import spade
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour, CyclicBehaviour
from spade.message import Message
from spade.template import Template
from google import genai
from google.genai import types

#https://aistudio.google.com/api-keys
API_KEY = os.getenv("GEMINI_API_KEY")


class ExtractorAgent(Agent):
    class ExtractBehaviour(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=20)
            if msg:
                print(f"\n[EXTRACTOR] Odebrano zlecenie od {msg.sender}:")
                print(f"[EXTRACTOR] Surowy tekst: {msg.body}")

                client = genai.Client(api_key=API_KEY)
                prompt = (
                    "Wyodrębnij z poniższego tekstu listę pytań i odpowiedzi. "
                    "Zwróć tablicę obiektów JSON z kluczami 'question' oraz 'answer'.\n\n"
                    f"Tekst:\n{msg.body}"
                )

                response = await client.aio.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    ),
                )

                reply = msg.make_reply()
                reply.set_metadata("performative", "inform")
                reply.set_metadata("protocol", "ReturnParsed")
                reply.body = response.text

                print("[EXTRACTOR] Wysyłam sparsowany JSON z powrotem do Orkiestratora...")
                await self.send(reply)

    async def setup(self):
        print(f"[EXTRACTOR] Gotowy ({self.jid})")
        template = Template()
        template.set_metadata("protocol", "ExtractionRequest")
        self.add_behaviour(self.ExtractBehaviour(), template)


class OrchestratorAgent(Agent):
    class PipelineBehaviour(OneShotBehaviour):
        async def run(self):
            raw_materials = (
                "Pyt. 1: Co to jest perceptron? Odp: Najprostsza sieć neuronowa.\n"
                "2) Jaka funkcja aktywacji zwraca wartości od 0 do 1? - Sigmoid"
            )

            msg = Message(to="extractor@localhost")
            msg.set_metadata("performative", "request")
            msg.set_metadata("protocol", "ExtractionRequest")
            msg.body = raw_materials

            print(f"[ORCHESTRATOR] Wysyłam materiały do Extractora...")
            await self.send(msg)

            reply = await self.receive(timeout=25)
            if reply and reply.get_metadata("protocol") == "ReturnParsed":
                parsed_data = json.loads(reply.body)
                print("\n[ORCHESTRATOR] Otrzymano ustrukturyzowany wynik:")
                print(json.dumps(parsed_data, indent=2, ensure_ascii=False))
            else:
                print("[ORCHESTRATOR] Błąd: Brak odpowiedzi od Extractora.")

            await self.agent.stop()

    async def setup(self):
        print(f"[ORCHESTRATOR] Gotowy ({self.jid})")
        self.add_behaviour(self.PipelineBehaviour())


async def main():
    extractor = ExtractorAgent("extractor@localhost", "haslo123")
    orchestrator = OrchestratorAgent("orchestrator@localhost", "haslo123")

    await extractor.start(auto_register=True)
    await orchestrator.start(auto_register=True)

    while orchestrator.is_alive():
        await asyncio.sleep(0.5)

    await extractor.stop()
    print("\nSystem zakończył pracę.")

# spade run
# GEMINI_API_KEY="twój_klucz" python3 test.py
if __name__ == "__main__":
    spade.run(main())
    