"use strict";

const DEFAULT_CHAT_HINT = "Enter to send · Shift + Enter for a new line";
const DEFAULT_IMAGE_META = "Square · 1 image";

const state = {
  chatMessages: [],
  busyGpu: false,
  isRecording: false,
  isTranscribing: false,
  lastSeed: null,
  mediaRecorder: null,
  mediaStream: null,
  audioChunks: [],
};

const el = {
  outputImage: document.getElementById("outputImage"),
  canvasOverlay: document.getElementById("canvasOverlay"),
  canvasStatusText: document.getElementById("canvasStatusText"),
  imagePromptInput: document.getElementById("imagePromptInput"),
  imageMetaText: document.getElementById("imageMetaText"),
  generateBtn: document.getElementById("generateBtn"),
  variationBtn: document.getElementById("variationBtn"),
  downloadBtn: document.getElementById("downloadBtn"),
  chatHistory: document.getElementById("chatHistory"),
  chatInput: document.getElementById("chatInput"),
  chatHint: document.getElementById("chatHint"),
  micBtn: document.getElementById("micBtn"),
  sendBtn: document.getElementById("sendBtn"),
};

function setChatHint(text, isError = false) {
  el.chatHint.textContent = text;
  el.chatHint.classList.toggle("is-error", isError);
}

function setImageMeta(text, isError = false) {
  el.imageMetaText.textContent = text;
  el.imageMetaText.classList.toggle("is-error", isError);
}

function updateActionLocks() {
  const locked = state.busyGpu;
  el.generateBtn.disabled = locked;
  el.variationBtn.disabled = locked;
  el.sendBtn.disabled = locked || state.isTranscribing;
  el.micBtn.disabled = state.isTranscribing;
}

function applyPromptToStudio(promptText, sourceButton = null) {
  el.imagePromptInput.value = promptText;
  el.imagePromptInput.classList.add("is-highlighted");
  el.imagePromptInput.focus();
  window.setTimeout(() => {
    el.imagePromptInput.classList.remove("is-highlighted");
  }, 1200);

  if (sourceButton) {
    const original = sourceButton.textContent;
    sourceButton.textContent = "Prompt applied";
    window.setTimeout(() => {
      sourceButton.textContent = original;
    }, 1500);
  }
}

function appendUserBubble(text) {
  const article = document.createElement("article");
  article.className = "chat-bubble chat-bubble-user";

  const author = document.createElement("span");
  author.className = "bubble-author";
  author.textContent = "You";

  const body = document.createElement("p");
  body.className = "bubble-text";
  body.textContent = text;

  article.append(author, body);
  el.chatHistory.appendChild(article);
  el.chatHistory.scrollTop = el.chatHistory.scrollHeight;
  return article;
}

function appendAssistantBubble(text, { thinking = false, isError = false } = {}) {
  const article = document.createElement("article");
  article.className = "chat-bubble chat-bubble-assistant";
  if (isError) {
    article.classList.add("chat-bubble-error");
  }

  const author = document.createElement("span");
  author.className = "bubble-author bubble-author-accent";
  author.textContent = "Assistant";

  const body = document.createElement("p");
  body.className = "bubble-text";
  if (thinking) {
    body.classList.add("is-thinking");
  }
  body.textContent = text;

  article.append(author, body);

  if (!thinking && !isError) {
    const useBtn = document.createElement("button");
    useBtn.type = "button";
    useBtn.className = "btn btn-secondary use-prompt-btn";
    useBtn.textContent = "Use this prompt";
    useBtn.addEventListener("click", () => applyPromptToStudio(body.textContent, useBtn));
    article.appendChild(useBtn);
  }

  el.chatHistory.appendChild(article);
  el.chatHistory.scrollTop = el.chatHistory.scrollHeight;
  return article;
}

function hydrateStarterButtons() {
  const buttons = el.chatHistory.querySelectorAll(".use-prompt-btn");
  for (const btn of buttons) {
    btn.addEventListener("click", () => {
      const bubble = btn.closest(".chat-bubble-assistant");
      const textEl = bubble ? bubble.querySelector(".bubble-text") : null;
      if (textEl) {
        applyPromptToStudio(textEl.textContent.trim(), btn);
      }
    });
  }
}

async function parseErrorDetail(response) {
  try {
    const data = await response.json();
    if (data && typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
  } catch {
    // ignore JSON parse failures
  }
  return `Request failed with status ${response.status}.`;
}

async function sendChatMessage() {
  if (state.busyGpu || state.isTranscribing) {
    return;
  }
  const text = el.chatInput.value.trim();
  if (!text) {
    setChatHint("Type or dictate a message before sending.", true);
    el.chatInput.focus();
    return;
  }

  setChatHint(DEFAULT_CHAT_HINT);
  el.chatInput.value = "";
  appendUserBubble(text);
  state.chatMessages.push({ role: "user", content: text });

  const pendingBubble = appendAssistantBubble("Thinking with local LLM…", { thinking: true });
  state.busyGpu = true;
  updateActionLocks();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: state.chatMessages }),
    });

    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }

    const data = await response.json();
    const reply = (data.reply || "").trim();
    state.chatMessages.push({ role: "assistant", content: reply });
    pendingBubble.remove();
    appendAssistantBubble(reply);
  } catch (err) {
    state.chatMessages.pop();
    pendingBubble.remove();
    appendAssistantBubble(err.message || "Could not reach the local assistant.", {
      isError: true,
    });
    setChatHint(err.message || "Assistant request failed.", true);
  } finally {
    state.busyGpu = false;
    updateActionLocks();
    el.chatInput.focus();
  }
}

async function generateStudioImage({ variation = false } = {}) {
  if (state.busyGpu) {
    return;
  }
  const prompt = el.imagePromptInput.value.trim();
  if (!prompt) {
    setImageMeta("Enter an image prompt first.", true);
    el.imagePromptInput.focus();
    return;
  }

  state.busyGpu = true;
  updateActionLocks();
  el.canvasStatusText.textContent = variation
    ? "Unloading chat model & generating variation with SDXL…"
    : "Unloading chat model & generating image with SDXL…";
  el.canvasOverlay.hidden = false;
  setImageMeta("Generating square image…");

  const payload = { prompt };
  if (variation && state.lastSeed !== null) {
    payload.avoid_seed = state.lastSeed;
  }

  try {
    const response = await fetch("/api/images/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }

    const data = await response.json();
    state.lastSeed = data.seed ?? null;
    el.outputImage.src = `${data.image_url}?t=${Date.now()}`;
    const seconds = typeof data.elapsed_seconds === "number" ? ` · ${data.elapsed_seconds}s` : "";
    setImageMeta(`${DEFAULT_IMAGE_META}${seconds}`);
  } catch (err) {
    setImageMeta(err.message || "Image generation failed.", true);
  } finally {
    el.canvasOverlay.hidden = true;
    state.busyGpu = false;
    updateActionLocks();
  }
}

function downloadCurrentImage() {
  const src = el.outputImage.getAttribute("src");
  if (!src) {
    return;
  }
  const cleanUrl = src.split("?")[0];
  const link = document.createElement("a");
  link.href = cleanUrl;
  link.download = `lightprompt-${Date.now()}.png`;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function pickSupportedAudioMime() {
  if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  return candidates.find((mime) => MediaRecorder.isTypeSupported(mime)) || "";
}

function releaseMediaStream() {
  if (state.mediaStream) {
    for (const track of state.mediaStream.getTracks()) {
      track.stop();
    }
    state.mediaStream = null;
  }
}

async function transcribeAudioBlob(blob) {
  state.isTranscribing = true;
  el.micBtn.classList.add("is-transcribing");
  updateActionLocks();
  setChatHint("Transcribing speech locally…");

  const formData = new FormData();
  const ext = blob.type.includes("ogg") ? "ogg" : blob.type.includes("wav") ? "wav" : "webm";
  formData.append("audio", blob, `recording.${ext}`);

  try {
    const response = await fetch("/api/transcribe", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }

    const data = await response.json();
    const transcript = (data.text || "").trim();
    if (!transcript) {
      setChatHint("No speech detected. Try speaking a bit closer to the mic.", true);
      return;
    }

    const current = el.chatInput.value.trim();
    el.chatInput.value = current ? `${current} ${transcript}` : transcript;
    el.chatInput.focus();
    setChatHint("Transcribed! Press Send or Enter to ask the assistant.");
  } catch (err) {
    setChatHint(err.message || "Speech transcription failed.", true);
  } finally {
    state.isTranscribing = false;
    el.micBtn.classList.remove("is-transcribing");
    updateActionLocks();
  }
}

async function toggleMicRecording() {
  if (state.isTranscribing) {
    return;
  }

  if (state.isRecording && state.mediaRecorder) {
    state.isRecording = false;
    el.micBtn.classList.remove("is-recording");
    el.micBtn.title = "Click to speak";
    el.micBtn.setAttribute("aria-label", "Speak to transcribe");
    state.mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setChatHint("Microphone capture is unavailable in this browser context.", true);
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.mediaStream = stream;
    state.audioChunks = [];

    const mimeType = pickSupportedAudioMime();
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    state.mediaRecorder = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        state.audioChunks.push(event.data);
      }
    };

    recorder.onstop = () => {
      const recordedType = recorder.mimeType || mimeType || "audio/webm";
      const blob = new Blob(state.audioChunks, { type: recordedType });
      state.audioChunks = [];
      state.mediaRecorder = null;
      releaseMediaStream();

      if (blob.size > 0) {
        void transcribeAudioBlob(blob);
      } else {
        setChatHint("No audio captured.", true);
      }
    };

    recorder.start();
    state.isRecording = true;
    el.micBtn.classList.add("is-recording");
    el.micBtn.title = "Click to stop recording";
    el.micBtn.setAttribute("aria-label", "Stop recording");
    setChatHint("Recording… click the mic button again to stop.");
  } catch (err) {
    releaseMediaStream();
    setChatHint(
      err && err.name === "NotAllowedError"
        ? "Microphone permission was denied."
        : "Could not access microphone.",
      true
    );
  }
}

async function loadInitialStatus() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) {
      return;
    }
    const status = await response.json();
    const models = status.models || {};
    const missing = Object.entries(models)
      .filter(([, info]) => !info.ready)
      .map(([key]) => key);
    if (missing.length > 0) {
      setImageMeta(`Missing models (${missing.join(", ")}). Run download_models.py.`, true);
    }
  } catch {
    // non-fatal on initial load
  }
}

hydrateStarterButtons();
void loadInitialStatus();

el.generateBtn.addEventListener("click", () => void generateStudioImage({ variation: false }));
el.variationBtn.addEventListener("click", () => void generateStudioImage({ variation: true }));
el.downloadBtn.addEventListener("click", downloadCurrentImage);
el.sendBtn.addEventListener("click", () => void sendChatMessage());
el.micBtn.addEventListener("click", () => void toggleMicRecording());

el.chatInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    void sendChatMessage();
  }
});
