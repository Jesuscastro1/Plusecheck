"use strict";
const $ = (id) => document.getElementById(id),
  player = $("player");
let machine,
  tab,
  clips = [],
  scan,
  streamURL,
  source,
  busy = false;
let captureSettings = [];
function clearPhoto() {
  const img = $("guidePhoto");
  if (img.src) URL.revokeObjectURL(img.src);
  img.removeAttribute("src");
  img.hidden = true;
  $("photo").value = "";
}
$("photo").onchange = () => {
  const f = $("photo").files[0];
  clearPhoto();
  if (!f) return;
  if (!["image/jpeg", "image/png"].includes(f.type) || f.size > 10000000) {
    showStatus("Select a JPEG or PNG up to 10 MB.");
    return;
  }
  $("guidePhoto").src = URL.createObjectURL(f);
  $("guidePhoto").hidden = false;
};
function append(container, tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  $(container).append(el);
  return el;
}
function button(container, label, handler) {
  const el = append(container, "button", label);
  el.onclick = () => run(handler);
  return el;
}
function showStatus(t) {
  $("status").textContent = t;
}
async function run(fn) {
  if (busy) return;
  busy = true;
  document.querySelector("main").inert = true;
  showStatus("Working…");
  try {
    await fn();
    showStatus("");
  } catch (e) {
    showStatus(e.message || "Could not finish. Try again.");
  } finally {
    busy = false;
    document.querySelector("main").inert = false;
  }
}
async function api(path, data, method = data ? "POST" : "GET") {
  if (!localStorage.pulsecheckKey)
    localStorage.pulsecheckKey = Array.from(
      crypto.getRandomValues(new Uint8Array(32)),
      (x) => x.toString(16).padStart(2, "0"),
    ).join("");
  const r = await fetch("/api/" + path, {
    method,
    headers: {
      Authorization: "Bearer " + localStorage.pulsecheckKey,
      ...(data ? { "Content-Type": "application/json" } : {}),
    },
    body: data ? JSON.stringify(data) : undefined,
    cache: "no-store",
  });
  if (!r.ok) throw Error((await r.json()).error || "Request failed");
  if (r.status === 204) return;
  return r.headers.get("content-type")?.includes("audio") ? r.blob() : r.json();
}
function show(id) {
  for (const section of document.querySelectorAll("main>section"))
    section.hidden = section.id !== id;
  window.scrollTo(0, 0);
}
function resetAudio() {
  contextEnd = null;
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (streamURL) URL.revokeObjectURL(streamURL);
  scan = null;
}
async function home() {
  clearSample();
  clearPhoto();
  const machines = await api("machines");
  resetAudio();
  clips = [];
  show("home");
  $("list").replaceChildren();
  if (!machines.length)
    append("list", "p", "No machines yet. Start with a fan or pump.");
  for (const m of machines)
    button(
      "list",
      m.manufacturer +
        " " +
        m.model +
        " ↗\n" +
        m.category +
        " · " +
        m.mode +
        " · " +
        (m.version ? "Baseline v" + m.version : "Needs baseline"),
      () => select(m),
    );
}
function select(m) {
  machine = m;
  $("guidance").hidden = m.policy !== "v41_advisory";
  $("setup").textContent = [
    m.policy === "v41_advisory" ? "Guided comparison" : "Original comparison",
    m.position,
    m.orientation,
    m.device,
    m.mode,
  ]
    .filter(Boolean)
    .join(" · ");
  show("detail");
  $("name").textContent = m.manufacturer + " " + m.model;
  $("levels").replaceChildren();
  for (const key of ["mode", "device", "position"]) $(key).value = m[key];
  for (const key of ["repair", "place", "observation"]) $(key).value = "";
  $("verified").checked = false;
  verify();
  return switchTab(m.version ? "scan" : "enroll");
}
function verify() {
  $("verified").disabled =
    machine.condition !== "normal" && !$("repair").value.trim();
  if ($("verified").disabled) $("verified").checked = false;
}
function path(action) {
  return "machines/" + machine.id + "/" + action;
}
async function switchTab(name) {
  resetAudio();
  clearSample();
  $("reference").hidden = !machine.version;
  tab = name;
  clearClips();
  $("summary").textContent = [
    machine.category,
    machine.mode,
    machine.position,
    machine.device,
    machine.version ? "Baseline v" + machine.version : "Insufficient baseline",
  ].join(" · ");
  for (const el of document.querySelectorAll("[data-tab]")) {
    el.setAttribute("aria-pressed", String(el.dataset.tab === name));
    $(el.dataset.tab).hidden = el.dataset.tab !== name;
  }
  $("result").hidden = true;
  $("capture").hidden = name === "history";
  $("file").multiple = name === "enroll";
  $("task").textContent =
    {
      scan: "Listen for change",
      enroll: "Create a baseline",
      investigate: "Compare positions",
    }[name] || "";
  $("submit").hidden = name === "investigate";
  $("submit").textContent =
    name === "scan" ? "Analyze scan" : "Review and save baseline";
  if (name === "history") {
    $("rows").replaceChildren();
    const rows = await api(path("history"));
    const profiles = await api(path("baseline"));
    for (const p of profiles) {
      append(
        "rows",
        "p",
        "Baseline v" +
          p.revision +
          " · " +
          p.state +
          " · " +
          new Date(p.created).toLocaleDateString() +
          (p.repair ? " · " + p.repair : ""),
      );
      if (p.revision !== machine.version)
        button("rows", "Restore baseline v" + p.revision, async () => {
          if (
            !confirm(
              "Use this baseline for future scans? Saved scans stay unchanged.",
            )
          )
            return;
          machine = await api(path("rollback"), {
            version: p.revision,
            confirm: true,
          });
          await switchTab("history");
        });
    }
    if (!rows.length) append("rows", "p", "No scans recorded.");
    const max = rows.reduce((n, r) => Math.max(n, r.score), 1);
    for (const r of rows.reverse()) {
      const b = button(
        "rows",
        new Date(r.created).toLocaleString() +
          " · v" +
          r.version +
          " · " +
          r.trend.state +
          " · " +
          r.score.toFixed(2),
        async () => report(await api("analyses/" + r.id)),
      );
      const meter = document.createElement("meter");
      meter.max = max;
      meter.value = r.score;
      meter.setAttribute("aria-label", "Relative change");
      b.append(meter);
    }
  }
}
function clearClips() {
  captureSettings = [];
  $("settings").textContent = "";
  clips = [];
  $("clips").replaceChildren();
  $("quality").textContent = "";
  $("confirmPosition").checked = false;
  $("file").value = "";
}
function wav(samples, rate) {
  const buf = new ArrayBuffer(44 + 2 * samples.length),
    v = new DataView(buf);
  for (const [i, s] of [
    [0, "RIFF"],
    [8, "WAVEfmt "],
    [36, "data"],
  ])
    for (let j = 0; j < s.length; j++) v.setUint8(i + j, s.charCodeAt(j));
  for (const [i, n] of [
    [4, buf.byteLength - 8],
    [16, 16],
    [24, rate],
    [28, rate * 2],
    [40, buf.byteLength - 44],
  ])
    v.setUint32(i, n, true);
  for (const [i, n] of [
    [20, 1],
    [22, 1],
    [32, 2],
    [34, 16],
  ])
    v.setUint16(i, n, true);
  samples.forEach((n, i) =>
    v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, n)) * 32767, true),
  );
  return buf;
}
async function accept(buf, label) {
  if (buf.byteLength > 6000000)
    throw Error("Choose WAV files under 6 MB each.");
  if (String.fromCharCode(...new Uint8Array(buf, 8, 4)) !== "WAVE")
    throw Error("Choose a WAV file.");
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(
    buf.slice(0),
  );
  const left = audio.getChannelData(0),
    x =
      audio.numberOfChannels === 2 && !left.some(Boolean)
        ? audio.getChannelData(1)
        : left,
    rms = Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length),
    level = rms ? (20 * Math.log10(rms)).toFixed(1) + " dBFS" : "silent";
  if (tab === "investigate") {
    if (!$("place").value.trim()) throw Error("Enter a position label first.");
    append("levels", "li", $("place").value + " · " + level);
    $("place").value = "";
    return;
  }
  if (clips.length >= (tab === "enroll" ? 15 : 1))
    throw Error("Clear clips to replace the selection.");
  if (audio.duration < 5 || audio.duration > 30)
    throw Error("Use 5–30 seconds of sound.");
  const u = new Uint8Array(buf);
  let str = "";
  for (let i = 0; i < u.length; i += 8192)
    str += String.fromCharCode(...u.subarray(i, i + 8192));
  clips.push(btoa(str));
  captureSettings.push({});
  append(
    "clips",
    "li",
    label + " · " + audio.duration.toFixed(1) + " s · " + level,
  );
}
async function record() {
  clearSample();
  if (!navigator.mediaDevices?.getUserMedia)
    throw Error("Use HTTPS or localhost and grant microphone access.");
  const ctx = new AudioContext();
  let mic;
  try {
    await ctx.resume();
    mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        autoGainControl: false,
        noiseSuppression: false,
        echoCancellation: false,
      },
    });
    const sink = ctx.createScriptProcessor(4096, 1, 1),
      data = new Float32Array(12 * ctx.sampleRate);
    let i = 0;
    await new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(Error("Microphone timed out.")),
        18000,
      );
      sink.onaudioprocess = (e) => {
        const block = e.inputBuffer
          .getChannelData(0)
          .subarray(0, data.length - i);
        data.set(block, i);
        i += block.length;
        const peak = block.reduce((p, x) => Math.max(p, Math.abs(x)), 0);
        showStatus(
          "Recording · " +
            Math.ceil((data.length - i) / ctx.sampleRate) +
            " s left · " +
            (peak >= 0.999
              ? "Possible clipping"
              : peak < 0.002
                ? "Very quiet"
                : "Signal present"),
        );
        if (i === data.length) {
          clearTimeout(timer);
          sink.disconnect();
          resolve();
        }
      };
      ctx.createMediaStreamSource(mic).connect(sink);
      sink.connect(ctx.destination);
    });
    await accept(wav(data, ctx.sampleRate), "Microphone");
    const settings = mic.getAudioTracks()[0].getSettings();
    const applied = Object.fromEntries(
      [
        "sampleRate",
        "channelCount",
        "autoGainControl",
        "noiseSuppression",
        "echoCancellation",
      ]
        .filter((k) => k in settings)
        .map((k) => [k, settings[k]]),
    );
    if (tab !== "investigate")
      captureSettings[captureSettings.length - 1] = applied;
    $("settings").textContent =
      "Microphone settings · " +
      (Object.entries(applied)
        .map(([k, v]) => k + " " + v)
        .join(" · ") || "Not reported by browser");
  } catch (err) {
    if (err.name === "NotAllowedError")
      throw Error(
        "Microphone access denied. Allow access in this browser or choose a WAV file.",
      );
    throw err;
  } finally {
    mic?.getTracks().forEach((t) => t.stop());
    await ctx.close();
  }
}
async function submit() {
  if (tab === "enroll") {
    if (clips.length < 5 || clips.length > 15)
      throw Error("Collect 5–15 recordings before submitting.");
    if (
      machine.version &&
      !confirm(
        "Create a new baseline version? Previous scans keep their original baseline.",
      )
    )
      return;
    const r = await api(path("enrollment"), {
      clips,
      verified: $("verified").checked,
      confirmed_position: $("confirmPosition").checked,
      capture_settings: captureSettings,
      repair: $("repair").value,
    });
    const reviews = Object.values(r.reviews).map(
      (q, i) =>
        "Clip " +
        (i + 1) +
        ": " +
        (q.passed ? "accepted" : q.reasons.join(", ")),
    );
    if (["verified", "provisional"].includes(r.state)) {
      machine.version = r.version;
      $("verified").checked = false;
      $("repair").value = "";
      verify();
      await switchTab("enroll");
    }
    $("quality").textContent =
      r.state.replaceAll("_", " ") + " · " + reviews.join(" · ");
    return;
  }
  if (!clips.length) throw Error("Add a recording first.");
  const r = await api(path("analyze"), {
    clip: clips[0],
    capture_settings: captureSettings,
    ...Object.fromEntries(
      ["mode", "device", "position", "observation"].map((k) => [k, $(k).value]),
    ),
  });
  clearClips();
  await report(r);
}

let pictures = [];
let contextEnd = null;
$("zoom").onchange = () => {
  const view = $("viewport");
  $("timelineCharts").style.width = 100 * Number($("zoom").value) + "%";
  view.scrollLeft =
    view.scrollWidth * (+$("time").value / $("time").max) -
    view.clientWidth / 2;
};
function chart(canvas, draw) {
  const m = scan.maps,
    w = m.time_s.length,
    h = m.frequency_hz.length,
    ctx = canvas.getContext("2d");
  canvas.width = w;
  canvas.height = h;
  draw(ctx, w, h);
  const base = ctx.getImageData(0, 0, w, h);
  pictures.push(() => {
    ctx.putImageData(base, 0, 0);
    ctx.fillStyle = "white";
    ctx.fillRect((+$("time").value / $("time").max) * (w - 1), 0, 1, h);
    if (canvas.id !== "wave")
      ctx.fillRect(0, h - 1 - $("frequency").value, w, 0.45);
  });
  canvas.onclick = (e) => {
    const rect = canvas.getBoundingClientRect();
    $("time").value = ((e.clientX - rect.left) / rect.width) * $("time").max;
    if (canvas.id !== "wave")
      $("frequency").value = Math.floor(
        (1 - (e.clientY - rect.top) / rect.height) * h,
      );
    seek();
  };
}
function read() {
  if (!scan) return;
  const m = scan.maps,
    t = +$("time").value,
    b = +$("frequency").value,
    i = Math.round((t / $("time").max) * (m.time_s.length - 1));
  $("reading").textContent =
    t.toFixed(2) +
    " s · " +
    Math.round(m.frequency_hz[b]) +
    " Hz · " +
    m.difference_db[b][i].toFixed(1) +
    " dB change";
  pictures.forEach((fn) => fn());
}
function seek() {
  if (["original", "enhanced"].includes(source))
    player.currentTime = +$("time").value;
  read();
}
async function waveform(which, blob, reportScan) {
  const decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(
    await blob.arrayBuffer(),
  );
  if (scan !== reportScan) return;
  const x = decoded.getChannelData(0);
  const draw = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#75edd1";
    for (let i = 0; i < w; i++) {
      const part = x.subarray((i * x.length) / w, ((i + 1) * x.length) / w);
      const amp = (part.reduce((a, b) => Math.max(a, Math.abs(b)), 0) * h) / 2;
      ctx.fillRect(i, h / 2 - amp, 1, 2 * amp + 1);
    }
  };
  if (which === "original") chart($("wave"), draw);
  else {
    const c = $("referenceWave");
    c.width = $("wave").width;
    c.height = $("wave").height;
    draw(c.getContext("2d"), c.width, c.height);
    $("referenceDuration").textContent =
      decoded.duration.toFixed(1) + " s · separate timeline, no time alignment";
  }
}
async function audio(which, play = true, end = null) {
  const reportScan = scan;
  const blob = await api("analyses/" + scan.id + "/audio/" + which);
  if (scan !== reportScan) return;
  if (which === "original" && !play) await waveform(which, blob, reportScan);
  if (scan !== reportScan) return;
  contextEnd = end;
  if (streamURL) URL.revokeObjectURL(streamURL);
  streamURL = URL.createObjectURL(blob);
  source = which;
  player.src = streamURL;
  player.loop = $("repeatClip").checked;
  $("repeatClip").onchange = () => {
    player.loop = $("repeatClip").checked;
  };
  $("track").textContent =
    "Listening to " +
    which +
    (["original", "enhanced"].includes(which)
      ? " · linked cursor"
      : " · independent clip");
  if (["original", "enhanced"].includes(which)) seek();
  if (play) await player.play();
}
async function report(r) {
  resetAudio();
  scan = r;
  $("referenceWave").width = 1;
  $("referenceDuration").textContent = "";
  $("zoom").value = "1";
  $("timelineCharts").style.width = "100%";
  pictures = [];
  $("history").hidden = $("capture").hidden = true;
  $("result").hidden = false;
  clearSample();
  $("comparison").replaceChildren();
  $("timeline").replaceChildren();
  $("technical").hidden = !r.conditions;
  if (r.conditions) {
    const c = r.conditions;
    append("comparison", "h3", "Recording quality · " + c.status);
    for (const note of c.guidance) append("comparison", "p", note);
    append(
      "comparison",
      "p",
      "The device, position and mode labels match. Check the actual setup. One clip cannot reliably separate background noise.",
    );
    $("conditionMetrics").textContent =
      "Broadband shift " +
      c.gain_db.toFixed(1) +
      " dB · remaining difference " +
      c.shape_db.toFixed(1) +
      " dB. These are sound patterns, not verified operating states.";
    for (const item of c.timeline)
      append(
        "timeline",
        "li",
        item.start_s.toFixed(2) +
          "–" +
          item.end_s.toFixed(2) +
          " s · " +
          item.state,
      );
  }
  const m = r.maps,
    state = r.trend.state;
  $("outcome").textContent =
    state === "increasing"
      ? "Increasing acoustic change"
      : r.trend.recurring
        ? "Recurring acoustic change"
        : r.events.length
          ? "Acoustic change detected"
          : "No highlighted change detected";
  if (r.conditions?.guidance.length)
    $("outcome").textContent =
      "Check recording conditions · " + $("outcome").textContent;
  $("date").textContent = [
    new Date(r.created).toLocaleString(),
    "Baseline v" + r.version + " (" + r.baseline_state + ")",
    r.baseline_state === "verified"
      ? "Baseline condition confirmed by user"
      : "Comparison only, health unknown",
    "Change index " + r.score.toFixed(2),
    "vs first baseline " + r.original_score.toFixed(2),
    r.events.length
      ? "Further investigation recommended"
      : "Absence of events does not establish safety",
  ].join(" · ");
  for (const id of ["sounds", "events", "maps", "evidence"])
    $(id).replaceChildren();
  $("time").max = m.time_s.at(-1);
  $("time").value = 0;
  $("frequency").max = m.frequency_hz.length - 1;
  $("frequency").value = 0;
  for (const key of [
    "reference_db",
    "current_db",
    "difference_db",
    "anomaly",
  ]) {
    append(
      "maps",
      "h3",
      key === "anomaly"
        ? "Unusual sounds · scaled deviation"
        : key.split("_")[0] + " · dB",
    );
    const c = append("maps", "canvas", "");
    c.setAttribute("aria-label", key.replaceAll("_", " "));
    chart(c, (ctx, w, h) => {
      m[key].forEach((row, y) =>
        row.forEach((v, x) => {
          const diff = key === "difference_db",
            light =
              key === "anomaly"
                ? Math.min(86, 5 + 9 * v)
                : diff
                  ? Math.min(80, 12 + Math.abs(v) * 3)
                  : Math.min(90, Math.max(6, 70 + v * 0.72));
          ctx.fillStyle =
            "hsl(" + (diff ? (v > 0 ? 26 : 205) : 172) + " 80% " + light + "%)";
          ctx.fillRect(x, h - y - 1, 1, 1);
        }),
      );
      if (key === "difference_db")
        for (const e of r.events) {
          ctx.strokeStyle = "#ffef83";
          const start = m.frequency_hz.findIndex((f) => f >= e.low_hz),
            end = m.frequency_hz.findLastIndex((f) => f <= e.high_hz);
          ctx.strokeRect(
            (e.start_s / $("time").max) * w,
            h - end - 1,
            ((e.end_s - e.start_s) / $("time").max) * w,
            end - start + 1,
          );
        }
    });
  }
  for (const which of ["original", "enhanced", "reference"])
    button("sounds", "▶ " + which, () => audio(which));
  if (!r.events.length) append("events", "p", "No events flagged.");
  if (r.evidence_state === "suspected_contaminated_reference")
    append(
      "comparison",
      "p",
      "The reference may already contain a fault. Verify machine condition before re-enrollment.",
    );
  for (const e of r.events) {
    append(
      "events",
      "p",
      "Spectral change · " +
        (e.end_s - e.start_s).toFixed(2) +
        " s · peak near " +
        Math.round(e.peak_hz) +
        " Hz",
    );
    button("events", "Play with 1 s of context", () => {
      $("time").value = Math.max(0, e.start_s - 1);
      return audio("original", true, e.end_s + 1);
    });
    const progression = r.trend.event_progression?.find((p) => p.id === e.id);
    if (progression)
      append(
        "events",
        "p",
        (e.event_type || "Change") +
          " / " +
          progression.state +
          " / " +
          progression.matches +
          " earlier matches",
      );
    button(
      "events",
      "▶ " +
        e.start_s.toFixed(2) +
        "–" +
        e.end_s.toFixed(2) +
        " s · " +
        Math.round(e.low_hz) +
        "–" +
        Math.round(e.high_hz) +
        " Hz · " +
        e.change_db.toFixed(1) +
        " dB" +
        (e.repetition_s ? " · every " + e.repetition_s.toFixed(2) + " s" : ""),
      () => {
        $("time").value = e.start_s;
        $("frequency").value = m.frequency_hz.findIndex((f) => f >= e.peak_hz);
        read();
        return audio(e.id);
      },
    );
    if (e.change_db > 0)
      button("events", "Listen to filtered band", () =>
        audio("filter-" + $("strength").value + "-" + e.id),
      );
    else button("events", "Compare with reference", () => audio("reference"));
  }
  const evidence = r.explanation;
  append(
    "evidence",
    "p",
    r.observation
      ? "Your observation: " +
          r.observation +
          ". Manual matches use your description. Sound alone cannot identify a failed part."
      : "No symptom description supplied. Sound alone cannot identify a failed part.",
  );
  if (evidence.abstained)
    append(
      "evidence",
      "p",
      "No reviewed exact-model passage supports an explanation.",
    );
  for (const p of evidence.citations || []) {
    append("evidence", "blockquote", p.quotation);
    if (p.url.startsWith("https://")) {
      const a = append(
        "evidence",
        "a",
        p.title + " · p. " + p.page + " · " + p.section,
      );
      a.href = p.url;
      a.rel = "noreferrer";
      a.target = "_blank";
    }
  }
  append(
    "evidence",
    "p",
    evidence.next_steps || "Seek a qualified inspection.",
  );
  read();
  await audio("original", false);
  if (scan === r) {
    const ref = await api("analyses/" + r.id + "/audio/reference");
    await waveform("reference", ref, r);
  }
}
$("time").oninput = seek;
$("frequency").oninput = read;
player.ontimeupdate = () => {
  if (contextEnd !== null && player.currentTime >= contextEnd) {
    player.pause();
    contextEnd = null;
  }
  if (scan && ["original", "enhanced"].includes(source) && !player.paused) {
    $("time").value = player.currentTime;
    read();
  }
};
$("add").onclick = () => {
  $("create").reset();
  show("register");
};
$("create").onsubmit = (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target));
  run(async () => select(await api("machines", body)));
};
for (const b of document.querySelectorAll(".back")) b.onclick = () => run(home);
for (const b of document.querySelectorAll("[data-tab]"))
  b.onclick = () => run(() => switchTab(b.dataset.tab));
$("file").onchange = () =>
  run(async () => {
    const files = Array.from($("file").files);
    $("file").value = "";
    for (const f of files) {
      if (f.size > 6000000) throw Error("Use WAV files under 6 MB.");
      await accept(await f.arrayBuffer(), f.name);
    }
  });
$("repair").oninput = verify;
function clearSample() {
  const sample = $("sample");
  sample.pause();
  if (sample.src) URL.revokeObjectURL(sample.src);
  sample.removeAttribute("src");
  sample.hidden = true;
}
$("reference").onclick = () =>
  run(async () => {
    clearSample();
    const blob = await api(path("reference"));
    $("sample").src = URL.createObjectURL(blob);
    $("sample").hidden = false;
    await $("sample").play();
  });
$("review").onclick = () =>
  run(async () => {
    if (!clips.length) throw Error("Add a recording first.");
    const result = await api(path("review"), { clips });
    const reasons = Object.values(result.reviews).flatMap((q) => q.reasons);
    $("quality").textContent = [
      result.state.replaceAll("_", " "),
      result.remaining + " more needed to save",
      ...new Set([...reasons, ...result.changes.flatMap((c) => c.guidance)]),
    ].join(" · ");
  });
$("clear").onclick = clearClips;
$("mic").onclick = () => run(record);
$("submit").onclick = () => run(submit);
$("remove").onclick = () => {
  if (
    confirm(
      "Permanently delete this machine, all baselines and all recordings?",
    )
  )
    run(async () => {
      await api("machines/" + machine.id, null, "DELETE");
      await home();
    });
};
$("print").onclick = () => window.print();
run(home);
