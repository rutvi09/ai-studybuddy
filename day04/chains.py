from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from studybuddy.llm import get_llm


explain_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI StudyBuddy tutor.",
        ),
        (
            "human",
            "Explain {topic} for a {level} learner. "
            "Use clear, accurate language and keep the explanation under 120 words.",
        ),
    ]
)

explain_chain = explain_prompt | get_llm(temperature=0.2) | StrOutputParser()


revision_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Convert the supplied explanation into exactly 3 short revision bullet points.",
        ),
        (
            "human",
            "Explanation:\n{explanation}\n\n"
            "Return exactly 3 short bullets. "
            "Start each bullet with '- ' and do not add a heading or extra text.",
        ),
    ]
)

study_chain = (
    {"explanation": explain_chain}
    | revision_prompt
    | get_llm(temperature=0.1)
    | StrOutputParser()
)


def main() -> None:
    inputs = [
        {"topic": "Tokens", "level": "college"},
        {"topic": "Temperature", "level": "college"},
        {"topic": "Context Window", "level": "college"},
    ]

    for topic, revision in zip(
        ("Tokens", "Temperature", "Context Window"),
        study_chain.batch(inputs),
    ):
        print(f"\n{topic}\n{'-' * len(topic)}")
        print(revision)


if __name__ == "__main__":
    main()
