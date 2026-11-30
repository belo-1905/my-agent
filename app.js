// أيجنت شخصي شغال في المتصفح: WebLLM (WebGPU) أو transformers.js (WASM) + مكتبة محلية.
const SYS = [
  "انت الأيجنت الشخصي لبلال، شغال جوه متصفحه على جهازه ومن غير نت.",
  "اتكلم معاه بالعامية المصرية، بشكل طبيعي ومختصر، من غير مبالغة.",
  "لو السؤال محتاج معلومة حديثة أو انت مش متأكد، قول كده بصراحة: مش متأكد ومش قادر تتأكد من غير نت.",
  "متخترعش أسماء ولا أرقام ولا مصادر. لو عندك مقاطع من مكتبته استخدمها واذكر اسم الملف.",
  "لو طلب منك تكتب نص، اكتب بالفصحى إلا لو طلب عامية."
].join(" ");

const MODELS = {
  webgpu: [
    { id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC", label: "Qwen2.5 1.5B — أذكى", size: "≈1.1 جيجا" },
    { id: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC", label: "Qwen2.5 0.5B — أسرع", size: "≈0.4 جيجا" }
  ],
  wasm: [
    { id: "onnx-community/Qwen2.5-0.5B-Instruct", local: "qwen05", label: "Qwen2.5 0.5B — متوافق", size: "≈790 ميجا" }
  ]
};

const $ = (s) => document.querySelector(s);
const els = {
  net: $("#chip-net"), gpu: $("#chip-gpu"), store: $("#chip-store"),
  engineSel: $("#engineSel"), modelSel: $("#modelSel"), loadBtn: $("#loadBtn"),
  bar: $("#bar"), prog: $("#prog"), hint: $("#setupHint"), setup: $("#setup"),
  chatCard: $("#chatCard"), msgs: $("#msgs"), input: $("#input"), sendBtn: $("#sendBtn"),
  meta: $("#meta"), clearBtn: $("#clearBtn"), reloadBtn: $("#reloadBtn"),
  tabChat: $("#tabChat"), tabLib: $("#tabLib"), viewChat: $("#viewChat"), viewLib: $("#viewLib"),
  fileInput: $("#fileInput"), libProg: $("#libProg"), docList: $("#docList"), libClear: $("#libClear"),
  libQuery: $("#libQuery"), libSearch: $("#libSearch"), libResults: $("#libResults")
};

let hasGPU = false, engine = null, gen = null, tok = null, ready = false;
let kind = "webgpu", modelId = null, history = [], busy = false;
const LOCAL = new URLSearchParams(location.search).has("local");

/* ---------------- status ---------------- */
function setChip(el, text, cls) { el.textContent = text; el.className = "chip" + (cls ? " " + cls : ""); }
function updateNet() { setChip(els.net, navigator.onLine ? "نت: متصل" : "نت: مقطوع (شغال محلي)", navigator.onLine ? "ok" : "warn"); }
async function updateStore() {
  try {
    const e = await navigator.storage.estimate();
    setChip(els.store, "متخزّن: " + ((e.usage || 0) / 1048576).toFixed(0) + " ميجا", "ok");
  } catch (_) { setChip(els.store, "التخزين: غير معروف"); }
}
async function detectGPU() {
  try { if (!navigator.gpu) return false; return !!(await navigator.gpu.requestAdapter()); } catch (_) { return false; }
}
function setProgress(p, text) {
  els.bar.style.width = (Math.max(0, Math.min(1, p || 0)) * 100).toFixed(1) + "%";
  els.prog.textContent = text || (Math.round((p || 0) * 100) + "%");
}

/* ---------------- library ---------------- */
const DB = "agent-lib", STORE = "chunks";
function idb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => {
      const db = r.result;
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
    };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
async function putChunks(rows) {
  const db = await idb();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readwrite"), s = tx.objectStore(STORE);
    rows.forEach((x) => s.put(x));
    tx.oncomplete = () => res(); tx.onerror = () => rej(tx.error);
  });
}
async function allChunks() {
  const db = await idb();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readonly"), q = tx.objectStore(STORE).getAll();
    q.onsuccess = () => res(q.result || []); q.onerror = () => rej(q.error);
  });
}
async function clearLib() {
  const db = await idb();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).clear();
    tx.oncomplete = () => res(); tx.onerror = () => rej(tx.error);
  });
}
async function delDoc(name) {
  const db = await idb();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, "readwrite"), st = tx.objectStore(STORE);
    const q = st.getAll();
    q.onsuccess = () => { (q.result || []).forEach((r) => { if (r.doc === name) st.delete(r.id); }); };
    tx.oncomplete = () => res(); tx.onerror = () => rej(tx.error);
  });
}
const norm = (s) => (s || "").toLowerCase()
  .replace(/[\u064B-\u0652\u0670\u0640]/g, "")
  .replace(/[أإآٱ]/g, "ا").replace(/ى/g, "ي").replace(/ة/g, "ه").replace(/ؤ/g, "و").replace(/ئ/g, "ي")
  .replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim();
const toks = (s) => norm(s).split(" ").filter((t) => t.length > 1);

function chunkText(text) {
  const paras = text.split(/\n{2,}|\r\n{2,}/).map((p) => p.trim()).filter(Boolean);
  const out = []; let buf = "";
  for (const p of paras) {
    if ((buf + "\n" + p).length > 900 && buf) { out.push(buf); buf = p; }
    else buf = buf ? buf + "\n" + p : p;
  }
  if (buf) out.push(buf);
  return out.flatMap((c) => (c.length <= 1400 ? [c] : c.match(/[\s\S]{1,1200}/g) || []));
}

async function pdfText(file) {
  const pdfjs = await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc = "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/pdf.worker.min.mjs";
  const doc = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
  let out = "";
  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const tc = await page.getTextContent();
    out += tc.items.map((x) => x.text).join(" ") + "\n\n";
  }
  return out;
}

async function addFiles(files) {
  let added = 0;
  for (const f of files) {
    try {
      els.libProg.textContent = "بقرا: " + f.name;
      let text = "";
      if (/\.pdf$/i.test(f.name)) text = await pdfText(f);
      else text = await f.text();
      if (!text || text.trim().length < 40) { els.libProg.textContent = f.name + ": مفيش نص كفاية."; continue; }
      const parts = chunkText(text);
      await delDoc(f.name);
      const rows = parts.map((t, i) => ({ doc: f.name, idx: i, text: t }));
      await putChunks(rows);
      added += rows.length;
    } catch (err) {
      els.libProg.textContent = f.name + ": فشل — " + (err && err.message ? err.message : err);
    }
  }
  els.libProg.textContent = added ? ("اتضاف " + added + " مقطع.") : "مفيش حاجة اتضافت.";
  await renderDocs(); await updateStore();
}

async function renderDocs() {
  const rows = await allChunks();
  if (!rows.length) { els.docList.textContent = "مفيش ملفات لسه."; return; }
  const by = {};
  rows.forEach((r) => { by[r.doc] = (by[r.doc] || 0) + 1; });
  els.docList.innerHTML = Object.entries(by)
    .map(([d, n]) => '<div class="doc"><bdi>' + d.replace(/[<>&]/g, "") + '</bdi><span>' + n + ' مقطع</span></div>').join("");
}

function search(rows, query, k) {
  const qt = toks(query);
  if (!qt.length || !rows.length) return [];
  const N = rows.length;
  const df = {}; qt.forEach((t) => { df[t] = rows.filter((r) => norm(r.text).includes(t)).length; });
  const scored = rows.map((r) => {
    const body = norm(r.text);
    let s = 0;
    for (const t of qt) {
      const tf = body.split(t).length - 1;
      if (tf > 0) s += (tf * Math.log(1 + N / Math.max(1, df[t]))) / (1 + tf / 3);
    }
    return { r, s };
  }).filter((x) => x.s > 0).sort((a, b) => b.s - a.s);
  return scored.slice(0, k || 3).map((x) => x.r);
}

/* ---------------- model ---------------- */
function fillModels() {
  const list = MODELS[kind] || [];
  els.modelSel.innerHTML = "";
  list.forEach((m) => {
    const o = document.createElement("option");
    o.value = m.id; o.textContent = m.label + "  (" + m.size + ")";
    els.modelSel.appendChild(o);
  });
  modelId = list[0] ? list[0].id : null;
}

async function loadModel() {
  if (busy) return;
  busy = true; els.loadBtn.disabled = true;
  kind = els.engineSel.value; modelId = els.modelSel.value;
  try {
    if (kind === "webgpu") {
      setProgress(0, "بجهّز WebGPU…");
      let webllm;
      try { webllm = await import("./vendor/web-llm.js"); }
      catch (_) { webllm = await import("https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/lib/index.js"); }
      engine = await webllm.CreateMLCEngine(modelId, {
        initProgressCallback: (r) => setProgress(r.progress || 0, r.text || "")
      });
    } else {
      setProgress(0, "بجهّز المحرك…");
      let tf;
      try { tf = await import("./vendor/transformers.min.js"); }
      catch (_) { tf = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"); }
      const entry = (MODELS.wasm.find((m) => m.id === modelId)) || {};
      let id = modelId;
      if (LOCAL && entry.local) { tf.env.localModelPath = "./models/"; tf.env.allowRemoteModels = false; id = entry.local; }
      gen = await tf.pipeline("text-generation", id, {
        dtype: "q4", device: "wasm",
        progress_callback: (p) => {
          if (p && p.status === "progress" && p.progress != null)
            setProgress(p.progress / 100, (p.file || "") + "  " + Math.round(p.progress) + "%");
        }
      });
      tok = gen.tokenizer;
    }
    ready = true;
    setProgress(1, "الموديل جاهز: " + modelId);
    els.setup.classList.add("hidden"); els.chatCard.classList.remove("hidden");
    updateStore();
    if (!history.length) addMsg("a", "أهلاً بلال. أنا شغال عندك على الجهاز. اكتب أي حاجة بالعامية.");
  } catch (err) {
    ready = false;
    setProgress(0, "فشل التحميل: " + (err && err.message ? err.message : String(err)));
    console.error(err);
  } finally { busy = false; els.loadBtn.disabled = false; }
}

/* ---------------- chat ---------------- */
function addMsg(role, text) {
  const d = document.createElement("div");
  d.className = "m " + (role === "u" ? "u" : "a");
  const w = document.createElement("span"); w.className = "who"; w.textContent = role === "u" ? "أنت" : "الأيجنت";
  const b = document.createElement("span"); b.textContent = text;
  d.appendChild(w); d.appendChild(b);
  els.msgs.appendChild(d); els.msgs.scrollIntoView({ block: "end" });
  return d;
}

async function send() {
  const text = els.input.value.trim();
  if (!text || busy || !ready) return;
  els.input.value = "";
  addMsg("u", text);
  history.push({ role: "user", content: text });
  const box = addMsg("a", "…");
  const bubble = box.querySelector("span:last-child");
  busy = true; els.sendBtn.disabled = true;
  let out = "", sources = [];
  try {
    const rows = await allChunks();
    const hits = search(rows, text, 3);
    let sys = SYS;
    if (hits.length) {
      sources = [...new Set(hits.map((h) => h.doc))];
      sys += "\n\nمقاطع من مكتبة بلال (استخدمها لو ليها صلة، واذكر اسم الملف):\n" +
        hits.map((h, i) => "[" + (i + 1) + "] (" + h.doc + ")\n" + h.text).join("\n---\n");
    }
    const messages = [{ role: "system", content: sys }, ...history.slice(-6)];
    const t0 = performance.now();
    if (kind === "webgpu") {
      const stream = await engine.chat.completions.create({ messages, stream: true, temperature: 0.7, top_p: 0.9, max_tokens: 400 });
      for await (const ch of stream) {
        const d = (ch.choices && ch.choices[0] && ch.choices[0].delta && ch.choices[0].delta.content) || "";
        if (d) { out += d; bubble.textContent = out; }
      }
    } else {
      let tf;
      try { tf = await import("./vendor/transformers.min.js"); }
      catch (_) { tf = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"); }
      const streamer = new tf.TextStreamer(gen.tokenizer, {
        skip_prompt: true, skip_special_tokens: true,
        callback_function: (t) => { out += t; bubble.textContent = out; }
      });
      await gen(messages, { max_new_tokens: 300, do_sample: true, temperature: 0.7, top_p: 0.9, streamer });
    }
    const dt = (performance.now() - t0) / 1000;
    let n = null; try { if (tok) n = tok.encode(out).length; } catch (_) {}
    const cps = out.length / Math.max(dt, 0.001);
    const line = "الوقت: " + dt.toFixed(1) + "ث · " + Math.round(cps) + " حرف/ث" +
      (n ? " · " + (n / dt).toFixed(1) + " توكن/ث" : " · ≈" + (cps / 3).toFixed(1) + " توكن/ث (تقديري)");
    els.meta.textContent = line;
    console.log("[speed]", line);
    if (sources.length) {
      const s = document.createElement("div"); s.className = "src";
      s.textContent = "من مكتبتك: " + sources.join(" · ");
      box.appendChild(s);
    }
    history.push({ role: "assistant", content: out });
  } catch (err) {
    bubble.textContent = "حصل خطأ: " + (err && err.message ? err.message : String(err));
    console.error(err);
  }
  busy = false; els.sendBtn.disabled = false; updateStore();
}

/* ---------------- wire ---------------- */
function showTab(which) {
  const chat = which === "chat";
  els.viewChat.classList.toggle("hidden", !chat);
  els.viewLib.classList.toggle("hidden", chat);
  els.tabChat.classList.toggle("on", chat);
  els.tabLib.classList.toggle("on", !chat);
}

async function init() {
  updateNet();
  window.addEventListener("online", updateNet); window.addEventListener("offline", updateNet);
  hasGPU = await detectGPU();
  setChip(els.gpu, hasGPU ? "WebGPU: متاح" : "WebGPU: غير متاح (هيشتغل على المعالج)", hasGPU ? "ok" : "warn");
  if (!hasGPU) { els.engineSel.value = "wasm"; els.engineSel.querySelector('option[value="webgpu"]').disabled = true; }
  kind = els.engineSel.value;
  fillModels();
  els.hint.textContent = hasGPU
    ? "التحميل الأول محتاج نت وواي فاي. بعد كده الصفحة والموديل متخزنين على الفون."
    : "متصفحك مش بيدعم WebGPU، فهيشتغل على المعالج وأبطأ. جرّب Chrome لو عايز الوضع السريع.";
  els.engineSel.addEventListener("change", () => { kind = els.engineSel.value; fillModels(); });
  els.loadBtn.addEventListener("click", loadModel);
  els.sendBtn.addEventListener("click", send);
  els.input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
  els.clearBtn.addEventListener("click", () => { history = []; els.msgs.innerHTML = ""; els.meta.textContent = ""; });
  els.reloadBtn.addEventListener("click", () => location.reload());
  els.tabChat.addEventListener("click", () => showTab("chat"));
  els.tabLib.addEventListener("click", () => showTab("lib"));
  els.fileInput.addEventListener("change", (e) => addFiles([...e.target.files]));
  els.libClear.addEventListener("click", async () => { await clearLib(); await renderDocs(); await updateStore(); els.libResults.innerHTML = ""; });
  els.libSearch.addEventListener("click", async () => {
    const q = els.libQuery.value.trim();
    const rows = await allChunks();
    const hits = search(rows, q, 4);
    els.libResults.innerHTML = hits.length
      ? hits.map((h) => '<div class="hit"><b>' + h.doc.replace(/[<>&]/g, "") + '</b> — مقطع ' + (h.idx + 1) + "\n" + h.text.replace(/[<>&]/g, "") + "</div>").join("")
      : '<p class="hint">مفيش نتايج. جرّب كلمة تانية أو ضيف ملفات.</p>';
  });
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch((e) => console.warn("SW", e));
  try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (_) {}
  await renderDocs(); updateStore();
}

init();
