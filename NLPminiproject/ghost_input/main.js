const editor = document.querySelector(".editor");
const textarea = document.querySelector("textarea");
const mirror = document.querySelector(".mirror");
const typedText = document.querySelector(".typed");
const ghostText = document.querySelector(".ghost");

let currentValue = "";
let currentSuggestion = "";
let hasRendered = false;

function sendStreamlitMessage(type, fields = {}) {
  window.parent.postMessage(
    { isStreamlitMessage: true, type, ...fields },
    "*",
  );
}

function drawGhost() {
  const atEnd = textarea.selectionStart === textarea.value.length
    && textarea.selectionEnd === textarea.value.length;
  const suffix = atEnd && currentSuggestion
    ? `${textarea.value && !/\s$/.test(textarea.value) ? " " : ""}${currentSuggestion}`
    : "";

  typedText.textContent = textarea.value;
  ghostText.textContent = suffix;
  mirror.scrollTop = textarea.scrollTop;
  mirror.scrollLeft = textarea.scrollLeft;
}

function sendCurrentValue() {
  currentValue = textarea.value;
  drawGhost();
  sendStreamlitMessage("streamlit:setComponentValue", { value: currentValue });
}

function acceptSuggestion() {
  if (!currentSuggestion) return false;

  const spacer = textarea.value && !/\s$/.test(textarea.value) ? " " : "";
  textarea.value = `${textarea.value}${spacer}${currentSuggestion}`;
  textarea.setSelectionRange(textarea.value.length, textarea.value.length);
  sendCurrentValue();
  return true;
}

function applyRender(args) {
  const incomingValue = String(args.value ?? "");
  const incomingSuggestion = String(args.suggestion ?? "");

  if (!hasRendered || incomingValue !== currentValue) {
    currentValue = incomingValue;
    textarea.value = incomingValue;
  }
  currentSuggestion = incomingSuggestion;
  textarea.placeholder = String(args.placeholder ?? "I love");

  const theme = args.theme ?? {};
  if (theme.textColor) editor.style.setProperty("--text", theme.textColor);
  if (theme.secondaryBackgroundColor) {
    editor.style.setProperty("--surface", theme.secondaryBackgroundColor);
  } else if (theme.backgroundColor) {
    editor.style.setProperty("--surface", theme.backgroundColor);
  }
  if (theme.primaryColor) editor.style.setProperty("--primary", theme.primaryColor);
  const font = theme.font || theme.bodyFont;
  if (font) {
    textarea.style.fontFamily = font;
    mirror.style.fontFamily = font;
  }

  hasRendered = true;
  drawGhost();
  sendStreamlitMessage("streamlit:setFrameHeight", { height: Number(args.height) || 110 });
}

textarea.addEventListener("input", sendCurrentValue);
textarea.addEventListener("click", drawGhost);
textarea.addEventListener("keyup", drawGhost);
textarea.addEventListener("scroll", drawGhost);
textarea.addEventListener("keydown", (event) => {
  const cursorAtEnd = textarea.selectionStart === textarea.value.length
    && textarea.selectionEnd === textarea.value.length;

  if ((event.key === "Tab" || event.key === "ArrowRight") && cursorAtEnd && currentSuggestion) {
    event.preventDefault();
    acceptSuggestion();
  }
});

window.addEventListener("message", (event) => {
  const outerMessage = event.data;
  const message = typeof outerMessage?.type === "object"
    ? outerMessage.type
    : outerMessage;
  if (message?.type === "streamlit:render") {
    applyRender({ ...message.args, theme: message.theme });
  }
});

sendStreamlitMessage("streamlit:componentReady", { apiVersion: 1 });
sendStreamlitMessage("streamlit:setFrameHeight", { height: 110 });