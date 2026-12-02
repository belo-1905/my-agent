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
    { id: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC", label: "Qwen2.5 0.5B — أسرع", size: "≈0.4 جيجا" },
    { id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC", label: "Qwen2.5 1.5B — أذكى (محتاج رام أكتر)", size: "≈1.1 جيجا" }
  ],
  wasm: [
    { id: "onnx-community/Qwen2.5-0.5B-Instruct", dtype: "uint8", label: "Qwen2.5 0.5B — عربي أحسن", size: "≈512 ميجا" },
    { id: "onnx-community/SmolLM2-360M-Instruct-ONNX", dtype: "q4", label: "SmolLM2 360M — أخف (عربيته أضعف)", size: "≈386 ميجا" }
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
  libQuery: $("#libQuery"), libSearch: $("#libSearch"), libResults: $("#libResults"),
  tabLearn: $("#tabLearn"), viewLearn: $("#viewLearn"), learnList: $("#learnList"),
  learnInput: $("#learnInput"), learnAdd: $("#learnAdd"), learnMsg: $("#learnMsg"),
  devLine: $("#devLine"), crash: $("#crashCard"), crashMsg: $("#crashMsg"),
  crashRetry: $("#crashRetry"), wipeModel: $("#wipeModel")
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
let gpuLimits = null;
async function detectGPU() {
  try {
    if (!navigator.gpu) return false;
    const ad = await navigator.gpu.requestAdapter();
    if (!ad) return false;
    try {
      const L = ad.limits || {};
      gpuLimits = {
        workgroup: L.maxComputeWorkgroupStorageSize || 0,
        buffer: L.maxStorageBufferBindingSize || 0,
        invocations: L.maxComputeInvocationsPerWorkgroup || 0
      };
    } catch (_) { gpuLimits = null; }
    return true;
  } catch (_) { return false; }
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
const CACHE_NAME = "agent-model-v1";
const CHUNK = 4 * 1024 * 1024;
const META_KEY = "agent-model-meta";
const STAGE_KEY = "agent-stage";
let tfMod = null;
let BUNDLED = false;
async function detectBundled() {
  try { const r = await fetch("./model/qwen/config.json", { method: "HEAD" }); BUNDLED = r.ok; } catch (_) { BUNDLED = false; }
}


async function loadTF() {
  if (tfMod) return tfMod;
  try { tfMod = await import("./vendor/transformers.min.js"); }
  catch (_) { tfMod = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js"); }
  return tfMod;
}

function hfUrl(repo, file) { return "https://huggingface.co/" + repo + "/resolve/main/" + file; }
function filesFor(entry) {
  return ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "special_tokens_map.json", "onnx/model_" + entry.dtype + ".onnx"];
}
function readMeta() { try { return JSON.parse(localStorage.getItem(META_KEY) || "{}"); } catch (_) { return {}; } }
function saveMeta(url, m) { const a = readMeta(); a[url] = m; try { localStorage.setItem(META_KEY, JSON.stringify(a)); } catch (_) {} }
function setStage(s) { try { localStorage.setItem(STAGE_KEY, JSON.stringify({ stage: s, ts: Date.now() })); } catch (_) {} }
function clearStage() { try { localStorage.removeItem(STAGE_KEY); } catch (_) {} }
function lastStage() { try { return JSON.parse(localStorage.getItem(STAGE_KEY) || "null"); } catch (_) { return null; } }
function mb(n) { return Math.round(n / 1048576); }

/* تنزيل على أجزاء 4 ميجا: الذاكرة تفضل صغيرة، ولو المتصفح قفل بيكمل من مكانه */
async function downloadAll(entry, onProgress) {
  const cache = await caches.open(CACHE_NAME);
  const urls = filesFor(entry).map((f) => hfUrl(entry.id, f));
  const meta = readMeta();
  let total = 0;
  for (const u of urls) {
    if (!meta[u] || !meta[u].total) {
      const h = await fetch(u, { method: "HEAD" });
      if (!h.ok) throw new Error("الملف مش موجود على السيرفر: " + u.split("/").pop() + " (" + h.status + ")");
      const len = Number(h.headers.get("content-length") || 0);
      if (!len) throw new Error("مش عارف حجم " + u.split("/").pop());
      meta[u] = { total: len, chunks: Math.ceil(len / CHUNK), done: 0 };
      saveMeta(u, meta[u]);
    }
    total += meta[u].total;
  }
  let done = 0;
  for (const u of urls) done += Math.min(meta[u].done || 0, meta[u].total);
  onProgress(done, total);
  for (const u of urls) {
    const m = meta[u];
    for (let i = 0; i < m.chunks; i++) {
      const key = u + "?c=" + i;
      if (await cache.match(key)) continue;
      const start = i * CHUNK, end = Math.min(start + CHUNK, m.total) - 1;
      const r = await fetch(u, { headers: { Range: "bytes=" + start + "-" + end } });
      if (!r.ok) throw new Error("التنزيل وقف عند " + mb(start) + " ميجا (كود " + r.status + ")");
      if (r.status !== 206) throw new Error("السيرفر مش بيبعت الملف على أجزاء. جرّب تاني بعد شوية.");
      const buf = await r.arrayBuffer();
      if (!buf.byteLength) throw new Error("وصل جزء فاضي من السيرفر عند " + mb(start) + " ميجا");
      await cache.put(key, new Response(buf));
      m.done = Math.min(m.total, (m.done || 0) + buf.byteLength);
      saveMeta(u, m);
      done += buf.byteLength;
      onProgress(done, total);
    }
  }
  return urls;
}

/* نقرا الملف من الأجزاء المحفوظة كأنه ملف واحد، من غير ما نحطه كله في الذاكرة */
function makeCustomCache() {
  return {
    async match(req) {
      const url = typeof req === "string" ? req : req.url;
      const m = readMeta()[url];
      if (!m) return undefined;
      const cache = await caches.open(CACHE_NAME);
      if (!(await cache.match(url + "?c=0"))) return undefined;
      let idx = 0, reader = null;
      const stream = new ReadableStream({
        async pull(ctrl) {
          for (;;) {
            if (!reader) {
              if (idx >= m.chunks) { ctrl.close(); return; }
              const r = await cache.match(url + "?c=" + idx);
              if (!r) { ctrl.error(new Error("جزء ناقص من الموديل — نزّله تاني")); return; }
              reader = r.body.getReader();
            }
            const { done, value } = await reader.read();
            if (done) { reader = null; idx++; continue; }
            ctrl.enqueue(value); return;
          }
        }
      });
      return new Response(stream, { headers: { "content-length": String(m.total) } });
    },
    async put() { /* مش محتاجينه: الأجزاء متخزنة قبل كده */ }
  };
}

async function modelIsCached(entry) {
  try {
    const meta = readMeta(), cache = await caches.open(CACHE_NAME);
    for (const f of filesFor(entry)) {
      const u = hfUrl(entry.id, f), m = meta[u];
      if (!m || (m.done || 0) < m.total) return false;
      if (!(await cache.match(u + "?c=" + (m.chunks - 1)))) return false;
    }
    return true;
  } catch (_) { return false; }
}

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

function onTfProgress(p) {
  if (p && p.status === "progress" && p.progress != null)
    setProgress(p.progress / 100, "بيحمّل في الرام: " + (p.file || "") + " " + Math.round(p.progress) + "%");
}

async function loadWasmModel(entry) {
  const tf = await loadTF();
  if (BUNDLED) {
    tf.env.allowRemoteModels = false;
    tf.env.localModelPath = new URL("./model/", location.href).href;
    gen = await tf.pipeline("text-generation", "qwen", { dtype: "uint8", device: "wasm", progress_callback: onTfProgress });
  } else if (LOCAL && entry.local) {
    tf.env.localModelPath = "./models/"; tf.env.allowRemoteModels = false;
    gen = await tf.pipeline("text-generation", entry.local, { dtype: "q4", device: "wasm", progress_callback: onTfProgress });
  } else {
    setStage("download");
    await downloadAll(entry, (done, total) => {
      setProgress(done / total, "بينزّل الموديل: " + mb(done) + " / " + mb(total) + " ميجا");
    });
    setStage("load");
    setProgress(1, "الموديل نزل خلاص. بيحمّل في الرام دلوقتي… (أول مرة بتاخد وقت)");
    tf.env.useCustomCache = true; tf.env.customCache = makeCustomCache();
    try { tf.env.backends.onnx.wasm.numThreads = 1; } catch (_) {}
    gen = await tf.pipeline("text-generation", entry.id, { dtype: entry.dtype, device: "wasm", progress_callback: onTfProgress });
  }
  tok = gen.tokenizer;
}

async function loadModel() {
  if (busy) return;
  busy = true; els.loadBtn.disabled = true; els.crash.classList.add("hidden");
  kind = els.engineSel.value; modelId = els.modelSel.value;
  let entry = (MODELS[kind] || []).find((m) => m.id === modelId) || {};
  try {
    if (kind === "webgpu") {
      try {
        setStage("load");
        setProgress(0, "بجهّز WebGPU…");
        let webllm;
        try { webllm = await import("./vendor/web-llm.js"); }
        catch (_) { webllm = await import("https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/lib/index.js"); }
        engine = await webllm.CreateMLCEngine(modelId, {
          initProgressCallback: (r) => setProgress(r.progress || 0, r.text || "")
        });
      } catch (gpuErr) {
        console.warn("WebGPU failed, falling back to CPU", gpuErr);
        engine = null;
        const msg = (gpuErr && gpuErr.message) ? gpuErr.message : String(gpuErr);
        setProgress(0, "WebGPU مش قادر يشغّل الموديل ده على جهازك، بحوّل أوتوماتيك للمعالج…");
        els.crash.classList.remove("hidden");
        els.crashMsg.textContent = "المتصفح قال إن WebGPU مش مدعوم بالكامل على جهازك (" + msg.slice(0, 120) + "). مش مشكلة، هستخدم المعالج بداله — أبطأ شوية بس بيشتغل. سيب الصفحة مفتوحة.";
        kind = "wasm"; els.engineSel.value = "wasm";
        fillModels();
        entry = (MODELS.wasm || [])[0] || {};
        modelId = entry.id;
        await loadWasmModel(entry);
      }
    } else {
      await loadWasmModel(entry);
    }
    ready = true; clearStage();
    setProgress(1, "الموديل جاهز: " + modelId);
    els.setup.classList.add("hidden"); els.chatCard.classList.remove("hidden");
    updateStore();
    if (!history.length) addMsg("a", "أهلاً بلال. أنا شغال عندك على الجهاز. اكتب أي حاجة بالعامية.");
  } catch (err) {
    ready = false; clearStage();
    const m = err && err.message ? err.message : String(err);
    setProgress(0, "فشل التحميل: " + m);
    els.crash.classList.remove("hidden");
    els.crashMsg.textContent = "التحميل مكملش: " + m;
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
    learnFromUser(text);
    const rows = await allChunks();
    const hits = search(rows, text, 3);
    let sys = SYS + memoryPrompt();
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
      const tf = await loadTF();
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
    addFeedback(box, text);
  } catch (err) {
    bubble.textContent = "حصل خطأ: " + (err && err.message ? err.message : String(err));
    console.error(err);
  }
  busy = false; els.sendBtn.disabled = false; updateStore();
}

/* ---------------- smart learning (ذاكرة محلية، مش تدريب للموديل) ---------------- */
const MEM_KEY = "agent-learn-v1";
const MEM_DEFAULT = { facts: [], rules: [], samples: [] };
function readMem() {
  try {
    const m = JSON.parse(localStorage.getItem(MEM_KEY) || "{}");
    return { facts: m.facts || [], rules: m.rules || [], samples: m.samples || [] };
  } catch (_) { return { facts: [], rules: [], samples: [] }; }
}
function saveMem(m) { try { localStorage.setItem(MEM_KEY, JSON.stringify(m)); } catch (_) {} updateLearnCount(); }
function addFact(text, src) {
  text = String(text || "").trim().replace(/\s+/g, " ").slice(0, 300);
  if (text.length < 3) return null;
  const m = readMem();
  if (m.facts.some((f) => f.text === text)) return null;
  const f = { id: "f" + Date.now() + Math.random().toString(36).slice(2, 6), text, ts: Date.now(), src: src || "أنت" };
  m.facts.push(f); if (m.facts.length > 200) m.facts = m.facts.slice(-200);
  saveMem(m); return f;
}
function addRule(text) {
  text = String(text || "").trim().replace(/\s+/g, " ").slice(0, 400);
  if (text.length < 3) return null;
  const m = readMem();
  const r = { id: "r" + Date.now() + Math.random().toString(36).slice(2, 6), text, ts: Date.now() };
  m.rules.push(r); if (m.rules.length > 100) m.rules = m.rules.slice(-100);
  saveMem(m); return r;
}
function addSample(text) {
  text = String(text || "").trim().replace(/\s+/g, " ");
  if (text.length < 4 || text.length > 200) return;
  const m = readMem();
  if (m.samples.includes(text)) return;
  m.samples.push(text); if (m.samples.length > 12) m.samples = m.samples.slice(-12);
  saveMem(m);
}
function delMemItem(id) {
  const m = readMem();
  m.facts = m.facts.filter((x) => x.id !== id);
  m.rules = m.rules.filter((x) => x.id !== id);
  saveMem(m); renderLearn();
}
function learnFromUser(text) {
  const t = text.trim();
  addSample(t);
  const pats = [
    [/(?:^|\s)اسمي\s+([^\n،,.!؟]{2,30})/, (m) => "اسمه " + m[1].trim()],
    [/(?:أنا|انا)\s+(?:من|ساكن في|ساكن فى|عايش في|عايش فى)\s+([^\n،,.!؟]{2,30})/, (m) => "من/ساكن في " + m[1].trim()],
    [/(?:أنا|انا)\s*(\d{1,2})\s*(?:سنة|سنه|سنةً)/, (m) => "عمره " + m[1] + " سنة"],
    [/(?:بحب|أحب|احب)\s+([^\n،,.!؟]{2,40})/, (m) => "بيحب " + m[1].trim()],
    [/(?:مش بحب|ما بحبش|مابحبش|بكره)\s+([^\n،,.!؟]{2,40})/, (m) => "مش بيحب " + m[1].trim()],
    [/(?:شغلي|بشتغل|أشتغل)\s+([^\n،,.!؟]{2,40})/, (m) => "شغله " + m[1].trim()]
  ];
  for (const [re, make] of pats) {
    const m = t.match(re);
    if (m && m[1]) addFact(make(m), "اتعلمتها من كلامك");
  }
}
function memoryPrompt() {
  const m = readMem();
  let out = "";
  if (m.facts.length) out += "\n\nحاجات اتعلمتها عن بلال (استخدمها لو ليها صلة بالسؤال، ومتحشهاش كلها في الرد):\n" + m.facts.slice(-30).map((f) => "- " + f.text).join("\n");
  if (m.rules.length) out += "\n\nتصحيحات بلال ليك (التزم بيها في كل رد):\n" + m.rules.slice(-15).map((r) => "- " + r.text).join("\n");
  if (m.samples.length) out += "\n\nأمثلة من كلام بلال عشان تحاكي أسلوبه:\n" + m.samples.slice(-4).map((s) => "• " + s).join("\n");
  return out;
}
function updateLearnCount() {
  const m = readMem();
  const n = m.facts.length + m.rules.length;
  if (els.tabLearn) els.tabLearn.textContent = "تعلّمه" + (n ? " (" + n + ")" : "");
}
function renderLearn() {
  const m = readMem();
  const esc = (s) => String(s).replace(/[<>&]/g, "");
  let html = "";
  if (!m.facts.length && !m.rules.length) {
    html = '<p class="hint">لسه مفيش حاجة. اكتب تحت أي معلومة عنك، أو دُس "غلط" تحت أي رد وهو هيتعلم الصح.</p>';
  } else {
    html = m.facts.slice().reverse().map((f) =>
      '<div class="doc"><span>' + esc(f.text) + '<br><small style="color:var(--dim)">' + esc(f.src) + '</small></span><button class="ghost" data-del="' + f.id + '">امسح</button></div>').join("");
    if (m.rules.length) {
      html += '<p class="hint" style="margin-top:12px">تصحيحات:</p>' + m.rules.slice().reverse().map((r) =>
        '<div class="doc"><span>' + esc(r.text) + '</span><button class="ghost" data-del="' + r.id + '">امسح</button></div>').join("");
    }
  }
  els.learnList.innerHTML = html;
  els.learnList.querySelectorAll("button[data-del]").forEach((b) => b.addEventListener("click", () => delMemItem(b.getAttribute("data-del"))));
  updateLearnCount();
}

function addFeedback(box, question) {
  const bar = document.createElement("div");
  bar.className = "fb";
  const ok = document.createElement("button"); ok.className = "ghost"; ok.textContent = "صح ✓";
  const no = document.createElement("button"); no.className = "ghost"; no.textContent = "غلط ✗";
  const teach = document.createElement("button"); teach.className = "ghost"; teach.textContent = "علّمه";
  bar.appendChild(ok); bar.appendChild(no); bar.appendChild(teach);
  box.appendChild(bar);
  ok.addEventListener("click", () => {
    bar.innerHTML = '<span class="hint">تمام، سجلت إن الرد ده كان صح.</span>';
    addFact("سأل: " + question.slice(0, 80) + " — الرد ده كان صح", "تأكيد منك");
  });
  no.addEventListener("click", () => {
    bar.innerHTML = "";
    const inp = document.createElement("input");
    inp.type = "text"; inp.placeholder = "اكتب الإجابة الصح وأنا هفتكرها"; inp.className = "teachIn";
    const save = document.createElement("button"); save.textContent = "احفظ";
    bar.appendChild(inp); bar.appendChild(save);
    save.addEventListener("click", () => {
      const v = inp.value.trim();
      if (v) addRule("لما يسأل: " + question.slice(0, 80) + " → الصح: " + v);
      bar.innerHTML = '<span class="hint">' + (v ? "اتعلمتها، مش هنساها." : "مفيش حاجة اتكتبت.") + '</span>';
    });
  });
  teach.addEventListener("click", () => {
    bar.innerHTML = "";
    const inp = document.createElement("input");
    inp.type = "text"; inp.placeholder = "أي معلومة عنك تحب أفتكرها"; inp.className = "teachIn";
    const save = document.createElement("button"); save.textContent = "احفظ";
    bar.appendChild(inp); bar.appendChild(save);
    save.addEventListener("click", () => {
      const v = inp.value.trim();
      if (v) addFact(v, "علّمتها بنفسك");
      bar.innerHTML = '<span class="hint">' + (v ? "حفظتها." : "مفيش حاجة اتكتبت.") + '</span>';
    });
  });
}

/* ---------------- wire ---------------- */
function showTab(which) {
  const chat = which === "chat", lib = which === "lib", learn = which === "learn";
  els.viewChat.classList.toggle("hidden", !chat);
  els.viewLib.classList.toggle("hidden", !lib);
  els.viewLearn.classList.toggle("hidden", !learn);
  els.tabChat.classList.toggle("on", chat);
  els.tabLib.classList.toggle("on", lib);
  els.tabLearn.classList.toggle("on", learn);
  if (learn) renderLearn();
}

async function init() {
  updateNet();
  window.addEventListener("online", updateNet); window.addEventListener("offline", updateNet);
  hasGPU = await detectGPU();
  setChip(els.gpu, hasGPU ? "WebGPU: متاح" : "WebGPU: غير متاح (هيشتغل على المعالج)", hasGPU ? "ok" : "warn");
  if (!hasGPU) { els.engineSel.value = "wasm"; els.engineSel.querySelector('option[value="webgpu"]').disabled = true; }
  else if (gpuLimits && gpuLimits.workgroup && gpuLimits.workgroup < 32768) {
    els.engineSel.value = "wasm"; kind = "wasm"; fillModels();
    const o = els.engineSel.querySelector('option[value="webgpu"]');
    if (o) o.textContent = "سريع (WebGPU) — مش متوافق مع جهازك";
  }
  await detectBundled();
  kind = els.engineSel.value;
  fillModels();

  // معلومات الجهاز + تنبيه لو المتصفح قفل المرة اللي فاتت
  const dm = navigator.deviceMemory || null;
  const bits = [];
  if (dm) bits.push(dm + " جيجا رام");
  if (navigator.hardwareConcurrency) bits.push(navigator.hardwareConcurrency + " أنوية");
  try {
    const est = await navigator.storage.estimate();
    if (est.quota) bits.push("مساحة التخزين: " + Math.round(est.quota / 1073741824) + " جيجا");
  } catch (_) {}
  if (gpuLimits && gpuLimits.workgroup) bits.push("حد WebGPU: " + Math.round(gpuLimits.workgroup / 1024) + " كيلو");
  els.devLine.textContent = "جهازك: " + (bits.join(" · ") || "مش معروف للمتصفح");
  if (!hasGPU && dm && dm <= 4) {
    els.modelSel.value = "onnx-community/SmolLM2-360M-Instruct-ONNX";
    els.hint.textContent = "جهازك رامه " + dm + " جيجا، فاخترتلك الموديل الأخف. لو عايز عربي أحسن جرّب التاني، بس ممكن المتصفح يقفل.";
  }
  const st = lastStage();
  if (st && st.stage && st.stage !== "ready") {
    els.crash.classList.remove("hidden");
    els.crashMsg.textContent = st.stage === "download"
      ? "المتصفح قفل آخر مرة وانت بتنزّل الموديل. اللي نزل محفوظ، ولو دُست تاني هيكمّل من مكانه."
      : "المتصفح قفل آخر مرة وانت بتشغّل الموديل في الرام. التنزيل محفوظ، فمش هينزل تاني. لو قفل تاني: جرّب الموديل الأخف أو اقفل تطبيقات تانية.";
  }
  if (BUNDLED) {
    els.hint.textContent = "الموديل متحمّل جوه التطبيق، فمش محتاج نت خالص — حتى أول مرة.";
    els.modelSel.innerHTML = '<option value="bundled">bilo — Qwen2.5 0.5B (جوه التطبيق)</option>';
    modelId = "bundled";
  }
  els.hint.textContent = hasGPU
    ? "التحميل الأول محتاج نت وواي فاي. بعد كده الصفحة والموديل متخزنين على الفون."
    : "متصفحك مش بيدعم WebGPU، فهيشتغل على المعالج وأبطأ. جرّب Chrome لو عايز الوضع السريع.";
  els.engineSel.addEventListener("change", () => { kind = els.engineSel.value; fillModels(); });
  els.loadBtn.addEventListener("click", loadModel);
  els.sendBtn.addEventListener("click", send);
  els.input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
  els.clearBtn.addEventListener("click", () => { history = []; els.msgs.innerHTML = ""; els.meta.textContent = ""; });
  els.reloadBtn.addEventListener("click", () => location.reload());
  els.crashRetry.addEventListener("click", () => { els.crash.classList.add("hidden"); clearStage(); });
  els.wipeModel.addEventListener("click", async () => {
    try { await caches.delete(CACHE_NAME); } catch (_) {}
    try { localStorage.removeItem(META_KEY); } catch (_) {}
    clearStage(); location.reload();
  });
  els.tabChat.addEventListener("click", () => showTab("chat"));
  els.tabLib.addEventListener("click", () => showTab("lib"));
  els.tabLearn.addEventListener("click", () => showTab("learn"));
  els.learnAdd.addEventListener("click", () => {
    const v = els.learnInput.value.trim();
    if (!v) { els.learnMsg.textContent = "اكتب حاجة الأول."; return; }
    addFact(v, "علّمتها بنفسك");
    els.learnInput.value = "";
    els.learnMsg.textContent = "اتحفظت. هستخدمها في الردود الجاية.";
    renderLearn();
  });
  els.learnInput.addEventListener("keydown", (e) => { if (e.key === "Enter") els.learnAdd.click(); });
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
  await renderDocs(); updateStore(); renderLearn(); updateLearnCount();
}

init();
