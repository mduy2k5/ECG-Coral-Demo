"use strict";
const chart = document.getElementById("chart");
const slider = document.getElementById("position-slider");
const position = document.getElementById("position");
const timeline = document.getElementById("timeline");
const fullRecord = document.getElementById("full-record");

let duration = 0, span = 10, currentStart = 0, resetStart = 0;
let mounted = false, applying = false, dragging = false;
let lastFigure = "", lastCommand = null, generation = 0;
let pendingSlider = null, sliderFrame = null, viewportRevision = 0;
let lastSent = null, publishing = false, queuedArgs = null;
let renderChain = Promise.resolve();

function message(type, extra = {}) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...extra}, "*");
}
function clamp(value) {
  const maximum = Math.max(0, duration - span);
  return Math.min(maximum, Math.max(0, Number.isFinite(value) ? value : 0));
}
function updateSlider(value) {
  currentStart = clamp(value);
  slider.value = String(currentStart);
  position.value = currentStart.toFixed(1) + " s";
  slider.setAttribute("aria-valuetext", currentStart.toFixed(1) + " giây");
  const maximum = Math.max(0, duration - span);
  slider.style.setProperty("--progress", (maximum ? currentStart / maximum * 100 : 0) + "%");
}
function sendPosition() {
  if (lastSent !== null && Math.abs(lastSent - currentStart) < 1e-7) return;
  lastSent = currentStart;
  message("streamlit:setComponentValue", {
    value: {start: currentStart, span}, dataType: "json"
  });
}
function resizeFrame() {
  message("streamlit:setFrameHeight", {height: document.body.scrollHeight});
}
function eventRange(event) {
  if (Array.isArray(event["xaxis.range"])) return event["xaxis.range"].map(Number);
  if (event["xaxis.range[0]"] !== undefined) {
    return [Number(event["xaxis.range[0]"]), Number(event["xaxis.range[1]"])];
  }
  return null;
}
function processQueuedRender() {
  if (dragging || publishing || !queuedArgs) return;
  const args = queuedArgs;
  queuedArgs = null;
  renderChain = renderChain.then(() => render(args)).catch(console.error);
}
async function moveChart(value) {
  if (!mounted) return;
  const next = clamp(value);
  updateSlider(next);
  const range = chart.layout.xaxis.range;
  const end = Math.min(duration, next + span);
  if (Math.abs(Number(range[0]) - next) < 1e-7 && Math.abs(Number(range[1]) - end) < 1e-7) return;
  applying = true;
  try {
    await Plotly.relayout(chart, {"xaxis.range": [next, end], "xaxis.autorange": false});
  } finally {
    applying = false;
  }
}
function flushSlider() {
  if (sliderFrame !== null) cancelAnimationFrame(sliderFrame);
  sliderFrame = null;
  const next = pendingSlider;
  pendingSlider = null;
  if (next !== null) return moveChart(next);
  return Promise.resolve();
}
function beginInteraction() {
  dragging = true;
  viewportRevision += 1;
}
function finishInteraction() {
  if (!dragging) return;
  // Plotly dispatches its final relayout synchronously on mouseup.
  requestAnimationFrame(() => {
    dragging = false;
    processQueuedRender();
  });
}
chart.addEventListener("pointerdown", beginInteraction, {passive: true});
slider.addEventListener("pointerdown", beginInteraction, {passive: true});
window.addEventListener("pointerup", finishInteraction, {passive: true});
window.addEventListener("pointercancel", finishInteraction, {passive: true});
slider.addEventListener("input", () => {
  viewportRevision += 1;
  pendingSlider = Number(slider.value);
  updateSlider(pendingSlider);
  if (sliderFrame === null) sliderFrame = requestAnimationFrame(() => { void flushSlider(); });
});
slider.addEventListener("change", async () => {
  publishing = true;
  try {
    await flushSlider();
    resetStart = currentStart;
    sendPosition();
  } finally {
    publishing = false;
    processQueuedRender();
  }
});
async function onRelayout(event) {
  if (applying || !mounted) return;
  const range = eventRange(event);
  if (!range && !event["xaxis.autorange"]) return;
  const next = event["xaxis.autorange"] ? resetStart : range[0];
  updateSlider(next);
  await moveChart(currentStart);
  sendPosition();
}
function attachEvents() {
  chart.on("plotly_relayouting", event => {
    if (applying) return;
    const range = eventRange(event);
    if (range) updateSlider(range[0]);
  });
  chart.on("plotly_relayout", event => { void onRelayout(event); });
  chart.on("plotly_doubleclick", () => {
    viewportRevision += 1;
    void moveChart(resetStart).then(sendPosition);
    return false;
  });
}
async function render(args) {
  if (dragging || publishing) { queuedArgs = args; return; }
  const incoming = args.figure;
  const signature = JSON.stringify({...incoming, layout: {...incoming.layout, uirevision: null,
    xaxis: {...incoming.layout.xaxis, range: null}}});
  const nextDuration = Number(args.duration);
  const nextSpan = Math.min(Number(args.span), nextDuration);
  const newWindow = !mounted || nextDuration !== duration || nextSpan !== span;
  const commandChanged = args.command !== lastCommand;
  duration = nextDuration;
  span = nextSpan;
  const maximum = Math.max(0, duration - span);
  slider.max = String(maximum);
  slider.disabled = maximum === 0;
  timeline.hidden = maximum === 0;
  fullRecord.hidden = maximum !== 0;

  // An acknowledgement from Python must never pull the user's viewport back.
  // Only a changed window or an explicit "go to beat" command changes it.
  if (newWindow || commandChanged) {
    currentStart = clamp(Number(args.start));
    resetStart = currentStart;
  }
  lastCommand = args.command;
  updateSlider(currentStart);
  if (!mounted || signature !== lastFigure || newWindow) {
    const revision = viewportRevision;
    const thisGeneration = ++generation;
    const layout = {...incoming.layout, autosize: true,
      margin: {...incoming.layout.margin, l: 58, r: 14, t: 28, b: 42},
      uirevision: "ecg-timeline-" + thisGeneration,
      xaxis: {...incoming.layout.xaxis, range: [currentStart, Math.min(duration, currentStart + span)],
              autorange: false, automargin: true},
      yaxis: {...incoming.layout.yaxis, automargin: true},
    };
    const config = {displaylogo: false, displayModeBar: false, scrollZoom: false,
                    doubleClick: false, responsive: true};
    applying = true;
    try {
      if (!mounted) {
        await Plotly.newPlot(chart, incoming.data, layout, config);
        mounted = true;
        attachEvents();
      } else {
        await Plotly.react(chart, incoming.data, layout, config);
      }
      lastFigure = signature;
    } finally {
      applying = false;
    }
    // Keep input that arrived while Plotly was drawing.
    if (viewportRevision !== revision) await moveChart(currentStart);
  } else if (commandChanged) {
    await moveChart(currentStart);
  }
  resizeFrame();
}
window.addEventListener("message", event => {
  if (event.source !== window.parent || event.data?.type !== "streamlit:render") return;
  const args = event.data.args;
  if (dragging || publishing) { queuedArgs = args; return; }
  renderChain = renderChain.then(() => render(args)).catch(console.error);
});
window.addEventListener("resize", () => {
  if (mounted) void Plotly.Plots.resize(chart);
  resizeFrame();
});
new ResizeObserver(resizeFrame).observe(document.body);
message("streamlit:componentReady", {apiVersion: 1});
resizeFrame();
