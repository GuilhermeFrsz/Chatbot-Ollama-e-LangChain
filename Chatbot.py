from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

llm = OllamaLLM(
    model="phi3",
    temperature=0.3,
    num_predict=256,
    streaming=True
)

prompt = PromptTemplate.from_template(
    """Você é um assistente virtual local chamado "Sexta-feira", é educado, claro e direto.
    Responda sempre em português do Brasil.
    Use frases completas e bem estruturadas.
    Se não puder responder algo, explique o motivo de forma simples.

    Usuário: {pergunta}
    IA:"""
)

chain = prompt | llm

print("Chatbot IA Local")
print("Digite 'sair' para encerrar\n")

while True:
    pergunta = input("Você: ")

    if pergunta.lower() in ['sair', 'exit', 'quit']:
        print("IA: Até logo!")
        break

    print("IA: ", end="", flush=True)
    for chunk in chain.stream({"pergunta": pergunta}):
        print(chunk, end="", flush=True)
    print("\n")
