# Day 06 - A Chatbot That Remembers

## What I Learned

An LLM does not automatically remember earlier conversations. The application
provides earlier messages again as chat history so the model can use them in a
follow-up answer.

## Why LLMs Are Stateless

Each model call is separate. Unless the application sends earlier messages with a
new question, the model may not know what was discussed before.

## Chat Messages and Memory

- `SystemMessage` gives StudyBuddy its friendly study-assistant persona.
- `HumanMessage` contains something the student said.
- `AIMessage` contains StudyBuddy's response.

The chat function sends the existing messages together with the new user message,
then adds the assistant's reply to the history. This lets StudyBuddy answer
follow-up questions using earlier messages.

## History Trimming

The trimming rule keeps the system persona and the four most recent conversation
messages. Older messages are removed from the active history, so the model may no
longer be able to use those details.

## What StudyBuddy Remembered Before Trimming

Observation from my run: _Fill in after running the Day 06 chat._

## What StudyBuddy Remembered or Forgot After Trimming

Observation from my run: _Fill in after running the Day 06 chat._

## What I Observed During Testing

- Topic or details I shared: _Fill in after running the experiment._
- Before-trimming response: _Fill in after running the experiment._
- After-trimming response: _Fill in after running the experiment._
- What changed: _Fill in after running the experiment._
