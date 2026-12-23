# ai-studybuddy

# Day 03 - Open and Closed Models

## Topic
Open and Closed Models, Groq, Ollama and the LangChain Ecosystem.

## What I Learned
- Open and closed AI models differ in accessibility and usage.
- Groq provides cloud-based AI inference.
- Ollama allows running AI models locally.
- Models can be compared using response quality and speed.
- LangChain allows switching between different model providers.

## Model Comparison

| Prompt | Groq Large | Groq Small | Ollama |
|---|---:|---:|---:|
| Generative AI | 0.61s / 5 | 4.70s / 5 | 2.56s / 5 |
| AI Agent | 1.07s / 5 | 1.60s / 4 | 15.47s / 4 |
| Python Function | 0.63s / 5 | 1.18s / 5 | 2.84s / 5 |
| Average Time | 0.77s | 2.49s | 6.96s |
| Average Quality | 5.00 | 4.67 | 4.67 |

## My Conclusion

Groq Large was the fastest model in my comparison
and provided detailed, accurate responses.

Groq Small also performed well, with slightly
lower response quality on the AI agent prompt.

Ollama successfully ran locally without requiring
a cloud API, but took more time to generate
responses, especially for longer explanations.

## My Choice for StudyBuddy

I would choose Groq Large because it provided
good answer quality and the fastest response
times in my test.

Ollama is a useful alternative for local AI
experimentation and offline model usage.

## Day 03 Completed
