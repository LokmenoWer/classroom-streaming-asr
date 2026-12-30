"use strict";

const $ = id => document.getElementById(id);
const on = (id, callback) => $(id).addEventListener("click", callback);
const hidden = (id, value) => { $(id).hidden = Boolean(value); };
const labels = {all: "历史会话", starred: "星标", incomplete: "待核对", unfinished: "未结束", trash: "回收站"};
const empty = {
  all: "结束并保存第一节课后，就能在这里回看文稿和原声。",
  starred: "暂无星标。选中一节课，点右上方的星标即可收藏。",
  incomplete: "暂无需要核对的会话。", unfinished: "没有未结束的会话。", trash: "回收站是空的。"
};
const rate = 16000;
const audio = $("audio");
const narrow = window.matchMedia("(max-width:820px)");
const reduceMotion = window.matchMedia("(prefers-reduced-motion:reduce)");
const state = {
  category: "all", query: "", entries: [], cursor: "", loading: false,
  current: null, local: true, onlyFailed: false, listRequest: 0, docRequest: 0,
  timed: [], active: null, hits: [], hit: 0, edit: null, saving: false
};

function getKey() {
  const fragment = location.hash.slice(1);
  if (fragment) history.replaceState(null, "", location.pathname);
  try {
    if (fragment) sessionStorage.setItem("classroom", fragment);
    return fragment || sessionStorage.getItem("classroom");
  } catch { return fragment; }
}
const key = getKey();
const text = (tag, value, style) => {
  const node = document.createElement(tag);
  if (style) node.className = style;
  node.textContent = value;
  return node;
};
const icon = name => {
  const ns = "http://www.w3.org/2000/svg";
  const image = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#" + name);
  image.setAttribute("aria-hidden", "true");
  image.append(use);
  return image;
};
function button(name, style, run) {
  const el = text("button", "", style);
  el.title = name;
  el.setAttribute("aria-label", name);
  el.addEventListener("click", run);
  return el;
}
let toastTimer;
function toast(message, delay = 3600) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  hidden("toast", false);
  toastTimer = setTimeout(() => hidden("toast", true), delay);
}

function status(local) {
  state.local = local;
  $("mode").classList.toggle("online", !local);
  const label = local ? "本机只读" : "转录服务已连接";
  $("modeText").textContent = $("mobileStatus").textContent = label;
  $("mode").title = label;
  $("guideMode").textContent = local
    ? "正在读取电脑原文件。可以搜索、回听和导出。启动新版转录服务并开启历史访问后，点列表上方的刷新按钮即可校订。"
    : "已连接本机转录服务。电脑和手机共用已保存文稿，修改后在其他设备上刷新即可看到。";
}

async function request(data) {
  const invalid = "入口已失效，请从电脑重新打开“历史会话”。";
  if (!key) throw new Error(invalid);
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(), 20000);
  let reply;
  try {
    const response = await fetch("/api", {
      method: "POST", credentials: "omit", cache: "no-store", redirect: "error", signal: controller.signal,
      headers: {"Content-Type": "application/json", Authorization: "Bearer " + key}, body: JSON.stringify(data)
    });
    if (response.status === 403) reply = {type: "error", message: invalid};
    else if (!response.ok) reply = {type: "error", message: "操作失败，请检查输入并重试。"};
    else reply = await response.json();
  } catch {
    throw new Error(["edit", "update"].includes(data.op)
      ? "未收到保存确认。请先复制修改，刷新后核对文稿。" : "连接已中断，请确认电脑上的历史会话窗口仍在运行。");
  } finally { clearTimeout(deadline); }
  if (reply.type === "error") throw new Error(reply.message);
  if (reply.type !== "history" || reply.op !== data.op) throw new Error("无法解析文稿，请刷新重试。");
  return reply;
}

const pad = n => String(n).padStart(2, "0");
function clock(seconds) {
  const sec = Math.max(0, Math.floor(seconds || 0));
  return (sec >= 3600 ? Math.floor(sec / 3600) + ":" : "") + pad(Math.floor(sec / 60) % 60) + ":" + pad(sec % 60);
}
const shortDate = d => (d.getMonth() + 1) + "月" + d.getDate() + "日";
const hm = d => pad(d.getHours()) + ":" + pad(d.getMinutes());
const fullDate = d => d.getFullYear() + "年" + shortDate(d) + " " + hm(d);
const dayLabel = d => {
  const today = new Date(), yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);
  if (d.toDateString() === today.toDateString()) return "今天";
  if (d.toDateString() === yesterday.toDateString()) return "昨天";
  return (d.getFullYear() === today.getFullYear() ? "" : d.getFullYear() + "年") + shortDate(d);
};
const draft = item => ["recording", "paused"].includes(item.state);
const hasIssue = item => item.complete === false;
function titleFor(item) {
  if (item.trashed) return "回收站";
  if (draft(item)) return "未结束";
  if (hasIssue(item)) return "待核对";
  if (item.state === "legacy") return "早期录音";
  return "已保存";
}

function warning(code) {
  const [name, raw] = code.split(":", 2);
  const [left, right] = (raw || "").split("<").map(Number);
  const count = Number.isSafeInteger(left) && left > 0 ? left : null;
  const seconds = Math.ceil((right > left ? right - left : count) / rate);
  switch (name) {
    case "failed_segments": return count ? "有 " + count + " 段文稿校正失败" : "有片段校正失败";
    case "uncovered_audio": return seconds > 0 ? "约 " + seconds + " 秒录音未被识别覆盖" : "有录音未被识别覆盖";
    case "missing_audio": return right > left ? "约 " + seconds + " 秒录音未收到" : "录音未全部上传";
    case "audio_gaps": return count ? "录音中断 " + count + " 处" : "录音曾中断";
    case "edit_conflicts": return "有修改冲突，请核对文稿";
    case "pending_edits": return "有修改未同步";
    case "unprocessed_segments": return "部分录音尚未处理";
    default: return code;
  }
}

function renderRows() {
  const container = $("rows"), fragment = document.createDocumentFragment();
  let last;
  for (const item of state.entries) {
    const date = new Date(item.recorded_at_ms), day = dayLabel(date);
    if (day !== last) { fragment.append(text("h3", day, "group")); last = day; }
    const row = button(item.title + "，" + fullDate(date), "record", () => openLecture(item.lecture_id));
    row.dataset.id = item.lecture_id;
    row.setAttribute("aria-current", String(item.lecture_id === state.current?.item.lecture_id));
    const title = text("div", "", "record-title");
    if (item.starred) title.append(icon("star"));
    title.append(text("span", item.title));
    const info = text("div", "", "row");
    info.append(text("span", hm(date)), icon("wave"), text("span", clock(item.duration_samples / rate)));
    if (hasIssue(item) || draft(item)) info.append(text("span", titleFor(item), "badge"));
    row.append(title, text("p", item.preview || "暂无文稿", "preview"), info);
    fragment.append(row);
  }
  if (!state.entries.length && !state.loading) {
    const blank = text("div", state.query ? "没有找到匹配的课程。" : empty[state.category], "empty");
    if (state.query) {
      const reset = button("清除搜索", "", () => { $("query").value = ""; loadList(); });
      reset.textContent = "清除搜索";
      blank.append(reset);
    }
    fragment.append(blank);
  }
  container.replaceChildren(fragment);
}

function listInfo(message) {
  $("listInfo").textContent = message;
  hidden("listInfo", !message);
}

async function loadList({more = false, preserve = false, refresh = false} = {}) {
  if (more && (!state.cursor || state.loading)) return;
  const seq = ++state.listRequest;
  const term = $("query").value.trim();
  state.query = term;
  state.loading = true;
  $("listTitle").textContent = labels[state.category];
  $("reload").disabled = true;
  hidden("nextPage", true);
  listInfo("");
  try {
    const result = await request({op: "list", filter: state.category, query: term, limit: 60, cursor: more ? state.cursor : ""});
    if (seq !== state.listRequest) return;
    state.loading = false;
    status(result.desktop_mode === "local");
    const index = new Map(more ? state.entries.map(item => [item.lecture_id, item]) : []);
    for (const item of result.items) index.set(item.lecture_id, item);
    state.entries = Array.from(index.values());
    state.cursor = result.next_cursor;
    $("count").textContent = result.total + " 份";
    if (result.skipped) listInfo("另有 " + result.skipped + " 份文稿暂时无法读取。原文件已保留。");
    renderRows();
    if (!preserve && !more) $("shelf").scrollTop = 0;
    const active = state.current?.item.lecture_id;
    if (more) return;
    if (active && index.has(active)) {
      if (refresh || index.get(active).revision !== state.current.item.revision) await openLecture(active, true);
      return;
    }
    if (preserve && active && state.cursor) return;
    if (!preserve || !active) {
      clearDetail();
      if (!narrow.matches && state.entries.length) await openLecture(state.entries[0].lecture_id);
    }
  } catch (error) {
    if (seq !== state.listRequest) return;
    listInfo(error.message);
    if (!more && !preserve) { $("rows").replaceChildren(); $("count").textContent = ""; clearDetail(); }
  } finally {
    if (seq === state.listRequest) {
      state.loading = false;
      $("reload").disabled = false;
      hidden("nextPage", !state.cursor);
    }
  }
}

function clearDetail() {
  state.docRequest++;
  state.current = null;
  state.timed = [];
  state.active = null;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  hidden("detail", true);
  hidden("placeholder", false);
  document.body.dataset.view = "library";
}

async function openLecture(id, preserve = false) {
  const seq = ++state.docRequest;
  if (state.current?.item.lecture_id !== id) audio.pause();
  try {
    const result = await request({op: "read", lecture_id: id});
    if (seq !== state.docRequest) return;
    if (result.item.lecture_id !== id) throw new Error("会话不匹配，请重试。");
    showLecture(result, preserve && state.current?.item.lecture_id === id);
  } catch (error) { if (seq === state.docRequest) toast(error.message, 6200); }
}

function setFind(open, focus = false) {
  hidden("findBar", !open);
  $("findHere").setAttribute("aria-expanded", String(open));
  if (!open) $("term").value = "";
  if (focus && open) { $("term").focus(); $("term").select(); }
}

function showLecture(result, preserve) {
  closeMenus();
  const item = result.item;
  const seconds = preserve ? audio.currentTime : 0;
  const top = preserve ? $("paper").scrollTop : 0;
  audio.pause();
  state.current = result;
  state.active = null;
  if (!preserve) {
    state.onlyFailed = false;
    setFind(false);
  }
  status(result.desktop_mode === "local");
  document.body.dataset.view = "detail";
  hidden("placeholder", true);
  hidden("detail", false);
  document.querySelectorAll(".record").forEach(row =>
    row.setAttribute("aria-current", String(row.dataset.id === item.lecture_id)));
  $("title").textContent = item.title;
  $("meta").textContent = fullDate(new Date(item.recorded_at_ms)) + "　 · 　" + clock(item.duration_samples / rate)
    + "　 · 　" + item.char_count.toLocaleString("zh-CN") + " 字";
  $("note").textContent = result.note;
  hidden("note", !result.note);
  $("status").textContent = titleFor(item) + (state.local ? " · 只读" : "");
  $("status").classList.toggle("check", hasIssue(item) || draft(item));
  const organize = item.can_organize && !item.trashed;
  for (const id of ["favorite", "rename", "trashItem", "editTitle"]) hidden(id, !organize);
  hidden("restoreItem", !item.can_organize || !item.trashed);
  $("favorite").setAttribute("aria-pressed", String(item.starred));
  $("favorite").setAttribute("aria-label", $("favorite").title = item.starred ? "取消星标" : "星标");
  const alerts = result.issues.map(warning);
  if (draft(item)) alerts.unshift("本节课尚未结束，仅显示电脑已收到的部分");
  if (!result.media) alerts.push("录音暂不可用，仍可查看文稿");
  if (hasIssue(item) && !alerts.length) alerts.push("部分片段需要核对");
  $("issues").textContent = Array.from(new Set(alerts)).join("。");
  hidden("issues", !alerts.length);
  hidden("onlyFailed", !result.segments.some(part => part.failed && part.kind === "speech"));
  $("copyAll").disabled = !result.segments.some(p => p.text);
  $("srt").disabled = !result.segments.some(timedText);
  $("wav").disabled = !result.media || draft(item);
  hidden("player", !result.media);
  audio.removeAttribute("src");
  if (result.media) audio.src = result.media;
  audio.load();
  audio.playbackRate = Number($("rate").value);
  $("seek").max = String(item.audio_samples / rate);
  $("duration").textContent = clock(item.audio_samples / rate);
  if (seconds && result.media) audio.currentTime = Math.min(seconds, item.audio_samples / rate);
  playing(false);
  renderParts();
  tick();
  $("paper").scrollTop = top;
}

function paintMatches(node, phrase, term) {
  if (!term) return false;
  const expr = new RegExp(term.replace(/[.*+?^$()|[\]\\{}]/g, "\\$&"), "giu");
  let start = 0, count = 0;
  const result = document.createDocumentFragment();
  for (const match of phrase.matchAll(expr)) {
    result.append(phrase.slice(start, match.index), text("mark", match[0]));
    start = match.index + match[0].length;
    if (++count === 200) break;
  }
  if (!count) return false;
  result.append(phrase.slice(start));
  node.replaceChildren(result);
  return true;
}

function renderParts() {
  if (!state.current) return;
  const {item, segments, media} = state.current;
  const target = document.createDocumentFragment();
  const term = $("term").value.trim();
  state.active = null;
  state.hits = [];
  state.hit = 0;
  state.timed = [];
  $("onlyFailed").setAttribute("aria-pressed", String(state.onlyFailed));
  $("onlyFailed").textContent = state.onlyFailed ? "显示全部" : "只看待核对";
  for (const part of segments) {
    if (part.kind !== "speech" || (state.onlyFailed && !part.failed) || (!part.text && !part.failed && !part.edited)) continue;
    const when = clock(part.sample_start / rate);
    const entry = text("div", "", "phrase" + (part.failed ? " pending" : ""));
    const stamp = button("回听 " + when, "stamp", () => {
      if (entry === state.active && !audio.paused) { audio.pause(); return; }
      start(part.sample_start / rate);
    });
    if (media && part.sample_start < item.audio_samples) stamp.append(icon("play"));
    else stamp.disabled = true;
    stamp.append(when);
    const body = document.createElement("div");
    const paragraph = text("p", part.text || (part.failed ? "未能听清，请回听原声。" : "这段文字已清空。"), part.text ? "" : "missing");
    if (paintMatches(paragraph, part.text, term)) state.hits.push(entry);
    body.append(paragraph);
    if (part.failed || part.edited) {
      body.append(text("small", [part.failed ? "待核对" : "", part.edited ? "已校订" : ""].filter(Boolean).join(" · ")));
    }
    entry.append(stamp, body);
    if (item.can_edit && !item.trashed) {
      const edit = button("校订 " + when, "icon", () => editDialog(part));
      edit.append(icon("pen"));
      entry.append(edit);
    }
    target.append(entry);
    state.timed.push({part, entry});
  }
  if (!state.timed.length) target.append(text("p", "这节课暂时没有可显示的文字。", "empty"));
  $("parts").replaceChildren(target);
  if (term) focusHit(0);
  else $("hits").textContent = "";
  $("prevHit").disabled = $("nextHit").disabled = !state.hits.length;
  tick();
}

function reveal(node) {
  node.scrollIntoView({block: "center", behavior: reduceMotion.matches ? "instant" : "smooth"});
}

function focusHit(step) {
  const count = state.hits.length;
  if (!count) { $("hits").textContent = "未找到"; return; }
  state.hits[state.hit]?.classList.remove("match");
  state.hit = (state.hit + step + count) % count;
  $("hits").textContent = (state.hit + 1) + " / " + count;
  const node = state.hits[state.hit];
  node.classList.add("match");
  reveal(node);
}

function changeActive(node, active) {
  if (!node) return;
  node.classList.toggle("active", active);
  const stamp = node.querySelector(".stamp");
  const mark = stamp.querySelector("use");
  const running = active && !audio.paused;
  if (mark) mark.setAttribute("href", running ? "#pause" : "#play");
  stamp.setAttribute("aria-label", (running ? "暂停 " : "回听 ") + stamp.textContent);
}

function tick() {
  const seconds = audio.currentTime || 0;
  $("position").textContent = clock(seconds);
  if (!scrubbing) $("seek").value = String(seconds);
  const sample = Math.round(seconds * rate);
  const current = state.timed.find(({part}) => sample >= part.sample_start && sample < part.sample_end)?.entry;
  if (state.active !== current) {
    changeActive(state.active, false);
    state.active = current;
    changeActive(current, !audio.paused || seconds > 0);
  }
}

function playing(active) {
  $("toggle").replaceChildren(icon(active ? "pause" : "play"));
  $("toggle").setAttribute("aria-label", active ? "暂停回听" : "播放原声");
  $("toggle").classList.remove("waiting");
  changeActive(state.active, active || audio.currentTime > 0);
}
async function start(from) {
  if (!state.current?.media) return;
  if (Number.isFinite(from)) audio.currentTime = from;
  audio.playbackRate = Number($("rate").value);
  try { await audio.play(); }
  catch (error) { if (error.name !== "AbortError") toast("无法回听，请刷新会话后再试。"); }
}

function toggle() { if (audio.paused) start(); else audio.pause(); }
function skip(seconds) {
  audio.currentTime = Math.max(0, Math.min(audio.currentTime + seconds, Number($("seek").max)));
  tick();
}
let scrubbing = false;
audio.addEventListener("timeupdate", tick);
audio.addEventListener("play", () => playing(true));
audio.addEventListener("playing", () => playing(true));
audio.addEventListener("waiting", () => $("toggle").classList.add("waiting"));
audio.addEventListener("pause", () => playing(false));
audio.addEventListener("ended", () => playing(false));
audio.addEventListener("error", () => {
  if (audio.hasAttribute("src")) toast("原声暂时不可用，文件可能已更新。请刷新后重试。");
});
$("seek").addEventListener("input", () => { scrubbing = true; $("position").textContent = clock(Number($("seek").value)); });
$("seek").addEventListener("change", () => { scrubbing = false; audio.currentTime = Number($("seek").value); tick(); });
$("rate").addEventListener("change", () => { audio.playbackRate = Number($("rate").value); });
on("toggle", toggle);
on("rewind", () => skip(-10));
on("forward", () => skip(10));
on("current", () => {
  if (state.onlyFailed && !state.active) { state.onlyFailed = false; renderParts(); }
  if (state.active) reveal(state.active);
  else toast("这个位置没有对应的文稿。");
});

const transcript = () => state.current.segments.map(p => p.text).join("");
async function copy(value) {
  try {
    await navigator.clipboard.writeText(value);
    if ($("editor").open) $("copyDraft").textContent = "已复制";
    else toast("已复制全文");
  } catch { toast("剪贴板不可用，请直接选择文字复制。"); }
}

function srtTime(sample) {
  const ms = Math.floor(sample / 16);
  return pad(Math.floor(ms / 3600000)) + ":" + pad(Math.floor(ms / 60000) % 60) + ":"
    + pad(Math.floor(ms / 1000) % 60) + "," + String(ms % 1000).padStart(3, "0");
}
function timedText(part) { return part.kind === "speech" && part.sample_end > part.sample_start && part.text.trim(); }
function subtitles() {
  return state.current.segments.filter(timedText).map((part, i) =>
    (i + 1) + "\n" + srtTime(part.sample_start) + " --> " + srtTime(part.sample_end)
    + "\n" + part.text.replace(/[\r\n]+/g, " ") + "\n").join("\n");
}
function download(extension) {
  const result = state.current;
  const file = document.createElement("a");
  file.download = (result.item.title.replace(/[/\\:*?"<>|\x00-\x1f]/g, "_").replace(/[. ]+$/, "") || "课堂转录") + "." + extension;
  if (extension === "wav") {
    const size = ((result.item.audio_samples * 2 + 44) / 1048576).toFixed(1);
    if (!confirm("导出整段原录音？文件约 " + size + " MB。")) return;
    file.href = result.media;
  } else {
    const url = URL.createObjectURL(new Blob([extension === "srt" ? subtitles() : transcript()], {type: "text/plain;charset=utf-8"}));
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    file.href = url;
  }
  document.body.append(file);
  file.click();
  file.remove();
}

function editDialog(part = null) {
  if (state.saving) return;
  audio.pause();
  const {item, note} = state.current;
  state.edit = {item, part, note};
  $("editHeading").textContent = part ? "校订文稿" : "标题和备注";
  $("editHint").textContent = part
    ? clock(part.sample_start / rate) + " – " + clock(part.sample_end / rate) + "　只修改这段文字，原声和保存时的完整性提示会保留。"
    : "可以用课程名称、章节或考试范围整理文稿。";
  hidden("nameBlock", part);
  hidden("editError", true);
  $("copyDraft").textContent = "复制修改";
  $("name").value = item.title;
  $("fieldTitle").textContent = part ? "片段文字" : "备注";
  $("draft").value = part ? part.text : note;
  $("editor").showModal();
  const field = part ? $("draft") : $("name");
  field.focus();
  if (!part) field.select();
}

function dismissEditor() {
  if (state.saving || !state.edit) return;
  const {item, part, note} = state.edit;
  const dirty = part ? $("draft").value !== part.text : $("name").value !== item.title || $("draft").value !== note;
  if (dirty && !confirm("修改尚未保存到电脑。放弃这次修改？")) return;
  $("editor").close();
  state.edit = null;
}

function writeError(message) {
  if (!$("editor").open) { toast(message, 6000); return; }
  $("editError").textContent = message;
  hidden("editError", false);
}

async function saveChange(fields) {
  if (state.saving) return;
  const item = state.edit?.item || state.current.item;
  state.saving = true;
  ++state.docRequest;
  $("save").textContent = "保存中…";
  for (const id of ["save","cancelEdit","draft","name","favorite","actions"]) $(id).disabled = true;
  try {
    const result = await request({...fields, lecture_id: item.lecture_id, revision: item.revision});
    if ($("editor").open) $("editor").close();
    state.edit = null;
    const moved = result.item.trashed !== item.trashed;
    const removedStar = state.category === "starred" && !result.item.starred;
    if (state.current?.item.lecture_id === item.lecture_id) {
      if (moved || removedStar) clearDetail();
      else showLecture(result, true);
    }
    toast(moved ? (result.item.trashed ? "已移到回收站，可以随时恢复。" : "会话已恢复") : "已保存到电脑");
    await loadList({preserve: true});
  } catch (error) { writeError(error.message); }
  finally {
    state.saving = false;
    $("save").textContent = "保存";
    for (const id of ["save","cancelEdit","draft","name","favorite","actions"]) $(id).disabled = false;
  }
}

function saveEdit() {
  if (!state.edit) return;
  const title = $("name").value.trim(), value = $("draft").value;
  if (state.edit.part) {
    if (Array.from(value).length > 16000) return writeError("单个片段最多 16000 字。");
    return saveChange({op: "edit", segment_id: state.edit.part.id, text: value});
  }
  if (!title || Array.from(title).length > 80) return writeError("请输入 1 至 80 字的标题。");
  if (Array.from(value).length > 4000) return writeError("备注最多 4000 字。");
  return saveChange({op:"update", changes:{title, note:value}});
}

function closeMenus() {
  for (const id of ["menu", "exports"]) hidden(id, true);
  $("actions").setAttribute("aria-expanded", "false");
  $("export").setAttribute("aria-expanded", "false");
}
function menu(buttonID, area) {
  const open = $(area).hidden;
  closeMenus();
  hidden(area, !open);
  $(buttonID).setAttribute("aria-expanded", String(open));
  if (open) $(area).querySelector("button:not([hidden]):not(:disabled)")?.focus();
}

on("export", () => menu("export", "exports"));
on("actions", () => menu("actions", "menu"));
document.addEventListener("click", event => {
  if (!event.target.closest("#actions,#export")) closeMenus();
});
for (const id of ["help","mobileHelp","info"]) on(id, () => $("guide").showModal());
on("closeHelp", () => $("guide").close());
for (const id of ["txt","srt","wav"]) on(id, () => download(id));
on("copyAll", () => copy(transcript()));
on("copyDraft", () => copy((state.edit.part ? "" : $("name").value + "\n") + $("draft").value));
on("rename", () => editDialog());
on("editTitle", () => editDialog());
on("save", saveEdit);
on("cancelEdit", dismissEditor);
$("editor").addEventListener("cancel", event => { event.preventDefault(); dismissEditor(); });
$("editor").addEventListener("input", () => { $("copyDraft").textContent = "复制修改"; });
on("favorite", () => saveChange({op: "update", changes: {starred: !state.current.item.starred}}));
on("trashItem", () => {
  if (confirm("将这节课移到回收站？文稿和录音会保留，可以随时恢复。")) {
    saveChange({op: "update", changes: {trashed: true}});
  }
});
on("restoreItem", () => saveChange({op: "update", changes: {trashed: false}}));
on("onlyFailed", () => { state.onlyFailed = !state.onlyFailed; renderParts(); });
on("backList", () => { audio.pause(); document.body.dataset.view = "library"; });
on("findHere", () => { setFind($("findBar").hidden, true); renderParts(); });
on("hideFind", () => { setFind(false); renderParts(); });
on("prevHit", () => focusHit(-1));
on("nextHit", () => focusHit(1));
$("term").addEventListener("input", renderParts);
$("term").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.isComposing) focusHit(event.shiftKey ? -1 : 1);
});

let searchTimer;
$("query").addEventListener("input", () => {
  ++state.listRequest;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadList(), 260);
});
$("query").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.isComposing) { clearTimeout(searchTimer); loadList(); }
});
on("reload", () => { clearTimeout(searchTimer); loadList({refresh: true}); });
on("nextPage", () => loadList({more: true}));
for (const item of document.querySelectorAll("#filters button")) {
  item.addEventListener("click", () => {
    clearTimeout(searchTimer);
    for (const filter of document.querySelectorAll("#filters button")) filter.setAttribute("aria-pressed", String(filter === item));
    state.category = item.dataset.filter;
    $("query").value = "";
    loadList();
  });
}

document.addEventListener("keydown", event => {
  if (event.isComposing || $("editor").open || $("guide").open) return;
  const input = event.target.matches("input,textarea,select");
  if (event.key === "Escape") {
    if (!$("menu").hidden || !$("exports").hidden) closeMenus();
    else if (!$("findBar").hidden) { setFind(false); renderParts(); }
  } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "f" && state.current
             && (!narrow.matches || document.body.dataset.view === "detail")) {
    event.preventDefault();
    setFind(true, true);
  } else if (event.key === "/" && !input) {
    event.preventDefault();
    if (narrow.matches) $("backList").click();
    $("query").focus();
  } else if (event.code === "Space" && !input && !event.target.closest("button") && state.current?.media) {
    event.preventDefault();
    toggle();
  }
});
window.addEventListener("beforeunload", event => {
  if ($("editor").open || state.saving) { event.preventDefault(); event.returnValue = ""; }
});
loadList();
