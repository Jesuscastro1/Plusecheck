// Exercise the real loopback UI with seeded synthetic audio and an in-memory database.
// Needs pnpm install and an installed Google Chrome. Run with scripts/tasks.py smoke.
const {
  chromium,
} = require("../../frontend/node_modules/playwright-core");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const assert = require("node:assert/strict");
function clip(seed, tone = false) {
  const n = 160000,
    b = Buffer.alloc(n * 2 + 44);
  b.write("RIFF");
  b.writeUInt32LE(b.length - 8, 4);
  b.write("WAVEfmt ", 8);
  for (const [offset, value] of [
    [16, 16],
    [20, 1],
    [22, 1],
    [24, 16000],
    [28, 32000],
    [32, 2],
    [34, 16],
  ])
    b.writeUInt16LE(value, offset);
  b.write("data", 36);
  b.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    seed = (1664525 * seed + 1013904223) >>> 0;
    const signal =
      tone && i > 32000 && i < 48000
        ? 7000 * Math.sin((i * 2 * Math.PI * 3000) / 16000)
        : 0;
    b.writeInt16LE((seed / 4294967296 - 0.5) * 1200 + signal, 44 + i * 2);
  }
  return { name: "test" + seed + ".wav", mimeType: "audio/wav", buffer: b };
}
(async () => {
  const server = spawn(
    "python",
    [
      "-c",
      `from app.server import ThreadingHTTPServer, handler, Monitor, sqlite3
s=ThreadingHTTPServer(("127.0.0.1",0),handler(Monitor(sqlite3.connect(":memory:",check_same_thread=False))))
print(s.server_port,flush=True)
s.serve_forever()`,
    ],
    { stdio: ["ignore", "pipe", "inherit"] },
  );
  let browser, page;
  try {
    const port = await Promise.race([
      once(server.stdout, "data").then(([s]) => s.toString().trim()),
      once(server, "exit").then(() => {
        throw Error("Server exited");
      }),
    ]);
    browser = await chromium.launch({
      channel: "chrome",
      headless: true,
      args: ["--mute-audio"],
    });
    page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("dialog", (d) => d.accept());
    page.setDefaultTimeout(8000);
    await page.goto("http://127.0.0.1:" + port + "/");
    await page.locator("#add").focus();
    await page.keyboard.press("Enter");
    for (const key of ["manufacturer", "model", "mode", "position", "device"])
      await page.fill("[name=" + key + "]", "Sample");
    await page.selectOption("[name=condition]", "normal");
    await page.click("#create button");
    await page.click("[data-tab=scan]");
    await page.setInputFiles("#file", clip(15));
    await page.waitForSelector("#clips li");
    await page.click("#submit");
    await page.waitForFunction(() =>
      document
        .querySelector("#status")
        .textContent.includes("Insufficient baseline"),
    );
    await page.click("[data-tab=enroll]");
    await page.evaluate(() =>
      Object.defineProperty(navigator.mediaDevices, "getUserMedia", {
        value: () =>
          Promise.reject(new DOMException("Denied", "NotAllowedError")),
      }),
    );
    await page.click("#mic");
    await page.waitForFunction(() =>
      document.querySelector("#status").textContent.includes("access denied"),
    );
    await page.setInputFiles("#file", clip(1));
    await page.waitForSelector("#clips li");
    await page.click("#review");
    await page.waitForFunction(() =>
      document.querySelector("#quality").textContent.includes("4 more"),
    );
    await page.click("#clear");
    await page.check("#verified");
    await page.setInputFiles(
      "#file",
      [1, 2, 3, 4, 5, 7].map((i) => clip(i)),
    );
    await page.waitForSelector("#clips li:nth-child(6)");
    await page.click("#submit");
    await page.waitForFunction(() =>
      document.querySelector("#quality").textContent.includes("verified"),
    );
    await page.click("[data-tab=scan]");
    await page.click("#submit");
    await page.waitForFunction(() =>
      document.querySelector("#status").textContent.includes("Add a recording"),
    );
    await page.setInputFiles("#file", clip(6, true));
    await page.waitForSelector("#clips li");
    await page.fill("#mode", "Different load");
    await page.click("#submit");
    await page.waitForFunction(() =>
      document.querySelector("#status").textContent.includes("Incompatible"),
    );
    await page.fill("#mode", "Sample");
    const start = Date.now();
    await page.click("#submit");
    await page.waitForSelector("#events button");
    console.log("scan through rendered event ms", Date.now() - start);
    assert.equal(await page.locator("#maps canvas").count(), 4);
    for (const width of [390, 1280]) {
      await page.setViewportSize({ width, height: 844 });
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
        "overflow " + width,
      );
    }
    await page.click("#sounds button:nth-child(2)");
    await page.waitForFunction(
      () =>
        document.querySelector("#track").textContent.includes("enhanced") &&
        document.querySelector("#player").currentTime > 0,
    );
    await page.click("#events button:has-text('1 s of context')");
    await page.waitForFunction(() =>
      document.querySelector("#track").textContent.includes("original"),
    );
    await page.click("#events button:has-text('▶')");
    await page.waitForFunction(() =>
      document.querySelector("#track").textContent.includes("event-"),
    );
    await page.click("[data-tab=history]");
    await page.waitForSelector("#rows button");
    await page.click("#rows button");
    await page.waitForSelector("#maps canvas");
    await page.click("[data-tab=enroll]");
    await page.check("#verified");
    await page.setInputFiles(
      "#file",
      [11, 12, 13, 14, 15].map((i) => clip(i)),
    );
    await page.waitForSelector("#clips li:nth-child(5)");
    await page.click("#submit");
    await page.waitForFunction(() =>
      document.querySelector("#summary").textContent.includes("Baseline v2"),
    );
    await page.click("[data-tab=history]");
    for (const version of [1, 2]) {
      await page.click(
        "#rows button:has-text('Restore baseline v" + version + "')",
      );
      await page.waitForFunction(
        (v) =>
          document
            .querySelector("#summary")
            .textContent.includes("Baseline v" + v),
        version,
      );
    }
    await page.click("#remove");
    await page.waitForSelector("#add");
    assert.equal(await page.locator("#list button").count(), 0);
    assert.deepEqual(errors, []);
    console.log(
      browser.version(),
      "enrollment, analysis, maps, playback, mobile and desktop widths, history passed",
    );
  } catch (e) {
    if (page)
      console.error(
        await page
          .locator("body")
          .innerText()
          .then((s) => s.slice(-700)),
      );
    throw e;
  } finally {
    server.kill();
    if (browser) await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
