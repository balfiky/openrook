// Messages the character writes of its own accord.
//
// The page keeps one request open on /chat/inbox (the live channel). When the character writes
// first, the message arrives through it. When the page was closed, the messages wait on the
// server and are shown when the page is opened again (the inbox). A message counts as delivered
// only once this page has shown it and said so (/chat/inbox/ack); until then the server keeps
// returning it, so a page closed or reloaded in between loses nothing. This file only shows what
// arrived: what the character writes, and whether it writes at all, is its own decision.

const chat = window.OpenRookChat;
const WAIT_SECONDS = 25;
const RETRY_MS = 15000;
const shown = new Set();

function alreadyOnPage(text) {
  return Array.from(document.querySelectorAll('.message-row.assistant .msg-body'))
    .some(node => node.dataset.source === text);
}

function show(messages, { returning }) {
  const fresh = messages.filter(item => item && item.id && !shown.has(item.id));
  fresh.forEach(item => shown.add(item.id));
  const unseen = fresh.filter(item => typeof item.message === 'string' && item.message
    && !((!item.chat_id || item.chat_id === chat.chatId) && alreadyOnPage(item.message)));
  if (unseen.length && returning) {
    chat.addNotice(unseen.length === 1 ? 'One message arrived while you were away.'
      : unseen.length + ' messages arrived while you were away.');
  }
  for (const item of unseen) {
    // A message belongs to the conversation it was written into; one for another chat says so.
    if (item.chat_id && item.chat_id !== chat.chatId) {
      chat.addNotice('The next message was written into another of your conversations (' + item.chat_id + ').');
    }
    const row = chat.addMessage(item.message, 'assistant');
    const body = row && row.querySelector('.msg-body');
    if (body) body.dataset.source = item.message;
    if (row) {
      row.classList.add('arrived');
      if (item.chat_id) row.dataset.chatId = item.chat_id;
    }
  }
  return fresh.map(item => item.id);
}

async function acknowledge(ids) {
  if (!ids.length) return;
  await chat.authedFetch('/chat/inbox/ack', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ user_id: chat.userId, ids }),
  });
}

async function read(wait) {
  const url = '/chat/inbox?' + new URLSearchParams({ user_id: chat.userId, wait: String(wait) });
  const res = await chat.authedFetch(url);
  if (!res.ok) throw new Error('inbox ' + res.status);
  const data = await res.json();
  return Array.isArray(data.messages) ? data.messages : [];
}

async function listen() {
  try { await chat.historyReady; } catch (_) { /* the transcript is shown or it is not; arrivals still come */ }
  let returning = true;
  for (;;) {
    try {
      const messages = await read(returning ? 0 : WAIT_SECONDS);
      const seen = show(messages, { returning });
      // Shown (or already on the page): say so, so they are delivered and not returned again.
      await acknowledge(messages.filter(item => item && item.id && shown.has(item.id)).map(item => item.id));
      returning = false;
      if (seen.length === 0 && messages.length) {
        // Returned again before the acknowledgement landed: do not spin on it.
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    } catch (_) {
      // Signed out, the character being replaced, or the server away: try again later, quietly.
      await new Promise(resolve => setTimeout(resolve, RETRY_MS));
    }
  }
}

if (chat) listen();
