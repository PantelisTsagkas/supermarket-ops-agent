"""Chat with the agent in the terminal:  uv run ops-agent"""

import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from ops_agent.agent import ask, build_agent

EXAMPLES = [
    "Ποια προϊόντα θα τελειώσουν αυτή την εβδομάδα στο Περιστέρι;",
    "Πόσες φέτες έχουμε στον Πειραιά και υπάρχει προσφορά;",
    "Ένα ψυγείο γαλακτοκομικών δείχνει 7 βαθμούς. Τι κάνω;",
]


async def chat() -> None:
    agent = await build_agent(checkpointer=InMemorySaver())
    print("Supermarket Ops Agent. Type 'exit' to quit. Try:")
    for example in EXAMPLES:
        print(f"  - {example}")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = await ask(agent, question, thread_id="cli")
        print(f"\n{result.answer}")
        status = f"tools: {', '.join(result.tools_used) or 'none'} | grounded: {result.grounded}"
        if result.numbers_from_question:
            status += f" | from question: {', '.join(result.numbers_from_question)}"
        print(f"\n[{status}]")


def main() -> None:
    asyncio.run(chat())


if __name__ == "__main__":
    main()
