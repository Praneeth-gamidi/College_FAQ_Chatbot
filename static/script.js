const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const messages = document.querySelector("#messages");
const chatHistory = [];

function appendInlineFormatting(parent, text) {
  const boldPattern = /\*\*(.+?)\*\*/g;
  let position = 0;

  for (const match of text.matchAll(boldPattern)) {
    const start = match.index;
    parent.append(document.createTextNode(text.slice(position, start)));

    const boldText = document.createElement("strong");
    boldText.textContent = match[1];
    parent.append(boldText);
    position = start + match[0].length;
  }

  parent.append(document.createTextNode(text.slice(position)));
}

function createFormattedAnswer(text) {
  const answer = document.createElement("div");
  answer.classList.add("formatted-answer");
  let list = null;

  for (const line of text.split(/\r?\n/)) {
    const bullet = line.match(/^\s*\*\s+(.+)$/);
    if (bullet) {
      if (!list) {
        list = document.createElement("ul");
        answer.append(list);
      }

      const item = document.createElement("li");
      appendInlineFormatting(item, bullet[1]);
      list.append(item);
      continue;
    }

    list = null;
    if (!line.trim()) {
      continue;
    }

    const paragraph = document.createElement("p");
    appendInlineFormatting(paragraph, line);
    answer.append(paragraph);
  }

  return answer;
}

function addMessage(text, sender, answerDetails = null) {
  const bubble = document.createElement("div");
  bubble.classList.add("message", `${sender}-message`);

  const label = document.createElement("span");
  label.classList.add("message-label");
  label.textContent = sender === "user" ? "You" : "College helper";

  bubble.append(label);
  if (sender === "bot") {
    bubble.append(createFormattedAnswer(text));
  } else {
    const messageText = document.createElement("p");
    messageText.textContent = text;
    bubble.append(messageText);
  }

  if (sender === "bot" && answerDetails) {
    const details = document.createElement("details");
    details.classList.add("answer-details");

    const summary = document.createElement("summary");
    summary.textContent = "How this answer was found";
    details.append(summary);

    const status = document.createElement("p");
    status.classList.add("retrieval-status");
    status.textContent = answerDetails.groq_status;
    details.append(status);

    const timings = document.createElement("p");
    timings.classList.add("retrieval-timings");
    timings.textContent =
      `Rewriting: ${answerDetails.rewriting_time_ms.toFixed(1)} ms · ` +
      `Retrieval: ${answerDetails.retrieval_time_ms.toFixed(1)} ms · ` +
      `Generation: ${answerDetails.generation_time_ms.toFixed(1)} ms`;
    details.append(timings);

    const cacheStatus = document.createElement("p");
    cacheStatus.classList.add("retrieval-cache");
    cacheStatus.textContent = answerDetails.index_cache_reused
      ? "Embedding cache: reused"
      : "Embedding cache: built for this run";
    details.append(cacheStatus);

    for (const passage of answerDetails.passages) {
      const passageCard = document.createElement("section");
      passageCard.classList.add("retrieved-passage");

      const passageLabel = document.createElement("p");
      passageLabel.classList.add("passage-label");
      passageLabel.textContent =
        `PDF page ${passage.page} · Similarity (not confidence): ` +
        passage.similarity.toFixed(3);

      const passageText = document.createElement("p");
      passageText.classList.add("passage-text");
      passageText.textContent = passage.text;

      passageCard.append(passageLabel, passageText);
      details.append(passageCard);
    }

    if (answerDetails.passages.length === 0) {
      const noPassages = document.createElement("p");
      noPassages.classList.add("no-passages");
      noPassages.textContent = "No PDF passages were selected.";
      details.append(noPassages);
    }

    bubble.append(details);
  }

  messages.append(bubble);
  messages.scrollTop = messages.scrollHeight;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();

  if (!message) {
    addMessage("Please type a question before sending.", "bot");
    input.focus();
    return;
  }

  addMessage(message, "user");
  input.value = "";
  input.disabled = true;
  sendButton.disabled = true;

  const previousHistory = chatHistory.slice(-10);

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        chat_history: previousHistory,
      }),
    });

    if (!response.ok) {
      throw new Error(`The server replied with status ${response.status}.`);
    }

    const data = await response.json();
    if (typeof data.answer !== "string") {
      throw new Error("The server response did not contain an answer.");
    }
    addMessage(data.answer, "bot", data);
    chatHistory.push(
      { role: "user", content: message },
      { role: "assistant", content: data.answer },
    );
    if (chatHistory.length > 10) {
      chatHistory.splice(0, chatHistory.length - 10);
    }
  } catch {
    addMessage(
      "Sorry, I couldn't reach the chatbot. Check that the local server is running and try again.",
      "bot",
    );
  } finally {
    input.disabled = false;
    sendButton.disabled = false;
    input.focus();
  }
});
