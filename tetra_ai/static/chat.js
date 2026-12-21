// 文字はすべて textContent で入れる。会話やメールの中身が、画面の命令として動くことはない。
const $ = (id) => document.getElementById(id);
const name = document.body.dataset.name;
const drafts = new Map(); // 保存する前の選択。画面を描き直しても消さない
const opened = new Map();
let last = 0, shown = "", busy = 0;

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

async function api(path, method = "GET", data) {
  const response = await fetch(path, {
    method, headers: { "X-Tetra": "1", "Content-Type": "application/json" },
    body: data ? JSON.stringify(data) : undefined,
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || "うまくいきませんでした。もう一度試してください。");
  return result;
}

function status(text) { $("status").textContent = text; }

// ---------------------------------------------------------------- 会話

function bubble(text, kind = "") {
  $("thread").querySelector(".empty")?.remove();
  const node = h("div", { className: `bubble ${kind}` }, text);
  $("thread").append(node);
  return node;
}

function addTurn(turn) {
  const time = turn.created.slice(5, 16).replace("-", "/").replace("T", " ");
  $("thread").append(h("div", { className: "meta" }, turn.channel === "voice" ? `声 ${time}` : time));
  bubble(turn.question, "me");
  bubble(turn.reply);
  last = Math.max(last, turn.id);
}

function toEnd() { $("thread").scrollTop = $("thread").scrollHeight; }

async function refresh() {
  if (busy) return;
  let state;
  try { state = await api(`/api/state?after=${last}`); }
  catch { status(`${name}につながりません。起動しているか確かめてください。`); return; }
  if (busy) return; // 待っている間に送信が始まったら、二重に出さない
  if (state.turns.length) { state.turns.forEach(addTurn); toEnd(); }
  if (!last && !$("thread").children.length) {
    $("thread").append(h("p", { className: "empty" }, "声で話したことも、ここで打ったことも、同じ会話として続きます。"));
  }
  status(state.reviewing ? "記録を見直しています…" : state.learning ? "今の話を整理しています…" : "");
  drawCards(state.cards);
  drawGoogle(state.google);
}

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || busy) return;
  busy++;
  $("message").value = ""; grow();
  const mine = bubble(text, "me"), wait = bubble("考えています…");
  toEnd();
  try {
    const result = await api("/api/chat", "POST", { text });
    if (result.saved) { mine.remove(); wait.remove(); }
    else { $("thread").replaceChildren(); last = 0; }
    busy--;
    await refresh();
    if (!result.saved) bubble(result.reply);
  } catch (error) {
    busy--;
    wait.textContent = error.message; wait.classList.add("error");
    $("message").value ||= text; grow();
  }
  toEnd();
});

function grow() { const m = $("message"); m.style.height = "auto"; m.style.height = `${m.scrollHeight + 2}px`; }
$("message").addEventListener("input", grow);
$("message").addEventListener("keydown", (event) => {
  // 日本語の変換を決めるEnterでは送らない
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
});

// ---------------------------------------------------------------- 確かめたいこと

function draft(card) {
  if (!drafts.has(card.id)) {
    const a = card.answer;
    drafts.set(card.id, { kind: a?.kind || "chosen", choices: new Set(a?.choices || []), note: a?.note || "", problem: "", working: "" });
  }
  return drafts.get(card.id);
}

async function act(card, label, work, reset = true) {
  const d = draft(card);
  d.working = label; d.problem = ""; redraw();
  try { await work(); if (reset) drafts.delete(card.id); }
  catch (error) { d.problem = error.message; }
  d.working = ""; shown = "";
  await refresh();
}

function drawCard(card) {
  const d = draft(card), a = card.answer;
  const set = (change) => { change(); redraw(); };
  const other = (kind, label) => h("button", {
    type: "button", "aria-pressed": String(d.kind === kind),
    onclick: () => set(() => { d.kind = d.kind === kind ? "chosen" : kind; d.choices.clear(); }),
  }, label);
  const said = !a ? "" : a.kind === "unknown" ? "まだ分からない" : a.kind === "same" ? "ずれはない"
    : [...a.choices, a.note].filter(Boolean).join("、") || "どれも違う";
  const body = [
    h("p", {}, card.difference),
    h("dl", {}, h("dt", {}, "行動からの仮説"), h("dd", {}, card.hypothesis), h("dt", {}, "本人が話した思い"), h("dd", {}, card.word)),
    h("fieldset", { disabled: Boolean(d.working) },
      h("legend", {}, card.question),
      h("p", { className: "hint" }, "当てはまるものを選んでください。いくつでも選べます。"),
      card.options.map((option) => h("label", { className: "pick" }, h("input", {
        type: "checkbox", checked: d.choices.has(option),
        onchange: () => set(() => { d.kind = "chosen"; d.choices.has(option) ? d.choices.delete(option) : d.choices.add(option); }),
      }), option)),
      h("div", { className: "others" }, card.gap ? other("same", "ずれはない") : null, other("none", "どれも違う"), other("unknown", "まだ分からない")),
      h("textarea", { rows: 2, maxLength: 200, value: d.note, placeholder: "補足（書かなくても保存できます）", "aria-label": "補足", oninput: (e) => { d.note = e.target.value; } }),
      h("div", { className: "row" },
        h("button", {
          type: "button", className: "primary", disabled: d.kind === "chosen" && !d.choices.size,
          onclick: () => act(card, "答えを残して、提案を作り直しています…", () =>
            api(`/api/cards/${card.id}/answer`, "POST", { kind: d.kind, choices: [...d.choices], note: d.note })),
        }, a ? "答えを変える" : "答えを保存"),
        h("button", { type: "button", onclick: () => act(card, "候補を作り直しています…", () => api(`/api/cards/${card.id}/remake`, "POST")) }, "候補を作り直す"),
        a ? h("button", { type: "button", className: "plain", onclick: () => act(card, "答えを取り消しています…", () => api(`/api/cards/${card.id}/release`, "POST")) }, "答えを取り消す") : null,
      ),
    ),
    d.working ? h("p", { className: "hint", role: "status" }, d.working) : null,
    d.problem ? h("p", { className: "problem", role: "alert" }, d.problem) : null,
    drawSuggestions(card, a),
    h("details", { className: "row" }, h("summary", {}, `根拠を見返す（${card.records.length}件）`),
      card.records.map((r) => h("p", { className: "hint" }, `${r.day} ${r.side === "word" ? "本人の言葉" : r.kind}：${r.quote || r.text}`))),
    h("button", { type: "button", className: "plain", onclick: () => confirm("このカードを外しますか？") && act(card, "外しています…", () => api(`/api/cards/${card.id}`, "DELETE")) }, "このカードを外す"),
  ];
  return h("details", { className: "card", open: opened.get(card.id) ?? false, ontoggle: (e) => { if (e.target.classList.contains("card")) opened.set(card.id, e.target.open); } },
    h("summary", {}, h("span", { className: card.gap ? "tag gap" : "tag" }, card.gap ? "ずれの可能性" : "材料不足"), h("span", { className: "tag" }, card.topic),
      h("b", { className: "title" }, card.title), said ? h("span", { className: "hint" }, `あなたの答え：${said}`) : null),
    h("div", { className: "in" }, body));
}

function drawSuggestions(card, answer) {
  if (answer?.kind === "none" && !answer.note) return h("p", { className: "hint" }, "候補が合わなかったので、提案は出していません。補足を書くか、候補を作り直してください。");
  if (!card.suggestions.length) {
    return h("div", { className: "row" }, h("span", { className: "hint" }, "提案をまだ作れていません。"),
      h("button", { type: "button", onclick: () => act(card, "提案を作っています…", () => api(`/api/cards/${card.id}/suggest`, "POST"), false) }, "提案を作る"));
  }
  const settled = answer && answer.kind !== "unknown";
  return h("div", {}, h("p", { className: "hint" }, settled ? "あなたの答えに合わせた提案" : "仮説に基づく提案（答えると作り直します）"),
    card.suggestions.map((s) => h("button", {
      type: "button", className: "suggestion", "aria-pressed": String(Boolean(s.picked)),
      onclick: () => act(card, "", () => api(`/api/suggestions/${s.id}/pick`, "POST"), false),
    }, s.title, h("small", {}, s.reason))));
}

let cards = [];
function drawCards(next) {
  const key = JSON.stringify(next);
  if (key === shown) return;
  if (document.activeElement?.closest(".card textarea")) return; // 書いている途中で描き直さない
  shown = key; cards = next;
  // 新しいカードは、ずれがありそうなものを1枚だけ開く。どれも開いていなければ、ほかのカードでも開く
  const fresh = next.filter((c) => !opened.has(c.id));
  for (const id of opened.keys()) if (!next.some((c) => c.id === id)) opened.delete(id);
  fresh.forEach((c) => opened.set(c.id, false));
  const first = fresh.find((c) => !c.answer && c.gap) || (![...opened.values()].includes(true) && fresh.find((c) => !c.answer));
  if (first) opened.set(first.id, true);
  redraw();
}

function redraw() {
  // 描き直しても、キーボードで操作している場所を見失わないようにする
  const side = document.querySelector(".check"), parts = () => [...side.querySelectorAll("button, input, textarea, summary")];
  const place = parts().indexOf(document.activeElement);
  setTimeout(() => { if (place >= 0 && document.activeElement === document.body) parts()[place]?.focus({ preventScroll: true }); });
  const waiting = cards.filter((c) => !c.answer).sort((a, b) => b.gap - a.gap || b.id - a.id), done = cards.filter((c) => c.answer);
  $("waiting").replaceChildren(...(waiting.length ? waiting.map(drawCard) : [h("p", { className: "hint" }, "今、確かめたいことはありません。")]));
  $("answered").replaceChildren(...(done.length ? done.map(drawCard) : [h("p", { className: "hint" }, "まだありません。")]));
  $("count").textContent = waiting.length; $("count").hidden = !waiting.length;
}

$("review").addEventListener("click", async (event) => {
  event.target.disabled = true; status("記録を見直しています…");
  let message;
  try {
    const r = await api("/api/review", "POST");
    message = r.problem || (r.cards ? `確かめたいことが${r.cards}件増えました。` : "新しく確かめたいことはありませんでした。");
  } catch (error) { message = error.message; }
  event.target.disabled = false;
  await refresh(); status(message);
});

// ---------------------------------------------------------------- 覚えていること

async function drawMemory() {
  const data = await api("/api/records");
  const line = (r) => h("li", {}, h("span", {}, r.side === "word" ? `「${r.quote || r.text}」` : r.text, h("small", {}, `${r.day}　${r.topic}　${r.kind}`)),
    h("button", { type: "button", className: "plain", onclick: async () => { if (confirm("この記録と、これを使ったカードを外しますか？")) { await api(`/api/records/${r.id}`, "DELETE"); drawMemory(); refresh(); } } }, "外す"));
  for (const [id, list] of [["words", data.words], ["actions", data.actions]]) {
    $(id).replaceChildren(...(list.length ? list.map(line) : [h("li", {}, "まだありません。")]));
  }
}

let google = null;
function drawGoogle(services) {
  if (JSON.stringify(services) === google) return;
  google = JSON.stringify(services);
  const names = { gmail: "Gmail", calendar: "Googleカレンダー" }, problem = h("p", { className: "problem", role: "alert" });
  if (services.length) {
    $("google").replaceChildren(h("p", {}, `${services.map((s) => names[s]).join("、")}を読み取っています。`),
      h("button", { type: "button", onclick: async () => { if (confirm("Googleとの接続を切りますか？")) { await api("/api/google", "DELETE"); refresh(); } } }, "接続を切る"));
    return;
  }
  const file = h("input", { type: "file", accept: ".json", "aria-label": "Googleの設定ファイル" });
  const boxes = Object.entries(names).map(([key, label]) => h("label", { className: "pick" }, h("input", { type: "checkbox", value: key, checked: true }), label));
  $("google").replaceChildren(h("p", { className: "hint" }, "直近30日の、趣味や余暇の手がかりだけを読み取ります。メールで見るのは件名と、冒頭の短い抜粋だけです。送信や変更はできません。"), ...boxes,
    h("div", { className: "row" }, file, h("button", { type: "button", onclick: async () => {
      try {
        if (!file.files.length) throw new Error("Google Cloudで作ったJSONファイルを選んでください。作り方は docs/memory.md にあります。");
        const chosen = boxes.map((b) => b.firstChild).filter((b) => b.checked).map((b) => b.value);
        location.href = (await api("/api/google/connect", "POST", { client: await file.files[0].text(), services: chosen })).url;
      } catch (error) { problem.textContent = error.message; }
    } }, "つなぐ")), problem);
}

for (const button of document.querySelectorAll("[data-show]")) {
  button.addEventListener("click", () => {
    document.querySelector("main").dataset.view = button.dataset.show;
    for (const b of document.querySelectorAll("[data-show]")) b.setAttribute("aria-pressed", String(b === button));
    if (button.dataset.show === "memory") drawMemory();
  });
}

refresh().then(toEnd);
setInterval(() => { if (!document.hidden) refresh(); }, 3000);
