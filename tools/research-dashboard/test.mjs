// Local state tests only. The audio double dispatches playing synchronously.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

class Element {
  constructor(text = "") {
    this.textContent = text;
    this.options = [];
    this.style = { setProperty() {} };
    this.selectedIndex = -1;
    this.value = "";
  }
  add(opt) {
    this.options.push(opt);
    if (this.selectedIndex < 0) this.selectedIndex = 0;
  }
  replaceChildren(...nodes) {
    this.options = [];
    this.selectedIndex = -1;
    nodes.forEach(node => this.add(node));
  }
  append(node) { this.options.push(node); }
  getContext() { return { lineTo() {}, stroke() {} }; }
}
class AudioDouble {
  paused = true;
  currentTime = 0;
  play() {
    this.paused = false;
    this.onplaying();
    return Promise.resolve();
  }
  pause() { this.paused = true; }
}
const elements = new Map();
const document = {
  body: new Element(),
  createElement: () => new Element(),
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }
};
document.getElementById("strength").selectedIndex = 1;
const demo = {
  name: "test", waveform: [0,1], original: "original.wav",
  models: ["V2","V3.1"].map(name => ({
    name, audio: ["l","m","h"].map(n=>name+n), score: 1,
    spectrogram: "a", reconstruction: "b", heatmap: "c",
    events: [], timeline: [0,1], frequency: [0,1]
  }))
};
const html = readFileSync(new URL("./index.html", import.meta.url),"utf8");
const script = html.split("<script>")[1].split("</script>")[0];
runInNewContext(script + `
  blind.checked = true;
  blind.onchange();
  assert.equal(byId("rate").disabled,true);
  assert.equal(source.options[1].textContent,"Sample A");
  play();
  audio.currentTime=3.25;
  source.selectedIndex=1;
  source.onchange();
  assert.equal(audio.currentTime,3.25);
  assert.equal(audio.src,order[0].audio[1]);
  clarity.value="Clearer";
  artifacts.value="Minor";
  canRate();
  assert.equal(byId("rate").disabled,false);
  byId("rate").onclick();
  byId("rate").onclick();
  assert.equal(ratings.length,1);
  assert.equal(ratings[0].model,order[0].name);
  strength.selectedIndex=2;
  strength.onchange();
  assert.equal(byId("rate").disabled,true);
  assert.equal(audio.src,order[0].audio[2]);
  load();
  assert.equal(heard.size,0);
  assert.equal(ratings.length,1);
`, { document, window:{ samples:[demo] }, Audio:AudioDouble, Option:Element, assert });
console.log("Blind rating and synchronized switching state checks passed");
