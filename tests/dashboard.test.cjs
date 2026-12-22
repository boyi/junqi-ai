// Run with node --test tests/dashboard.test.cjs and jsdom 24.
const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { JSDOM } = require("jsdom");

const html = readFileSync("junqi/web/index.html", "utf8");
const flush = () => new Promise((resolve) => setImmediate(resolve));

async function page(t) {
  const requests = [];
  let tick;
  const dom = new JSDOM(html, {
    runScripts: "dangerously",
    beforeParse(w) {
      w.setInterval = (cb) => {
        tick = cb;
        return 1;
      };
      w.clearInterval = () => {
        tick = null;
      };
      w.fetch = (url, { body, signal }) =>
        new Promise((resolve, reject) => {
          requests.push({ data: JSON.parse(body), signal, resolve, reject });
        });
    },
  });
  const w = dom.window;
  t.after(() => w.close());
  const el = (id) => w.document.getElementById(id);
  const cell = (i) => el("board").querySelectorAll("button")[i];
  async function respond(op, data, status = 200) {
    const req = requests.shift();
    assert.equal(req?.data.op, op);
    req.resolve({ ok: status === 200, status, json: async () => data });
    await flush();
  }
  await respond("catalog", {
    pieces: "空 工兵 排长 连长 营长 团长 旅长 师长 军长 司令 炸弹 地雷 军旗 暗子".split(" "),
    models: ["TACTIC-001"],
    logs: ["demo"],
  });
  const cells = Array(60).fill(0);
  cells[30] = 9;
  cells[31] = 3;
  cells[56] = 12;
  cells[25] = cells[51] = cells[1] = -13;
  const base = {
    token: "match",
    side: 0,
    cells,
    setup: true,
    turn: 0,
    result: null,
    legal: [],
    beliefs: {},
    quiet: 0,
    moved: Array(60).fill(false),
    events: [],
  };
  await respond("new", base);
  async function begin() {
    el("begin").click();
    await respond("begin", {
      ...base,
      setup: false,
      legal: [
        [30, 36],
        [30, 25],
      ],
    });
  }
  return { el, cell, respond, requests, base, begin, tick: () => tick(), running: () => !!tick };
}

test("instant selection and preview keep DOM identity and roll back a rejected swap", async (t) => {
  const { el, cell, requests, respond } = await page(t);
  const button = cell(30);
  const map = el("board").querySelector("svg");
  cell(56).click();
  cell(31).click();
  assert.equal(requests.length, 0);
  cell(56).click();
  button.click();
  assert(button.classList.contains("selected"));
  cell(31).click();
  assert.equal(button.textContent, "连长");
  assert.equal(cell(31).textContent, "司令");
  cell(31).click();
  cell(30).click();
  assert.equal(requests.length, 1);
  await respond("swap", { error: "布阵不合法" }, 400);
  assert.equal(cell(30), button);
  assert.equal(button.textContent, "司令");
  assert.equal(el("board").querySelector("svg"), map);
  assert.equal(el("notice").textContent, "布阵不合法");
});

test("lost response resyncs once without retrying the move", async (t) => {
  const { el, cell, requests, respond, begin, base } = await page(t);
  await begin();
  cell(30).click();
  assert(cell(36).classList.contains("target"));
  cell(36).click();
  assert.equal(cell(36).textContent, "司令");
  assert.equal(cell(30).textContent, "");
  const req = requests.shift();
  assert.equal(req.data.op, "move");
  req.reject(Error("offline"));
  await flush();
  const cells = base.cells.slice();
  cells[36] = cells[30];
  cells[30] = 0;
  await respond("show", { ...base, setup: false, cells, events: [[0, 30, 36, 0, -1, -1]] });
  assert.equal(cell(36).textContent, "司令");
  assert(!cell(36).classList.contains("pending"));
  assert.equal(requests.length, 0);
  assert.equal(el("board").getAttribute("aria-busy"), "false");
});

test("finished match plays from setup, with flag reveal and a separate omniscient view", async (t) => {
  const { el, cell, requests, respond, begin, base, tick, running } = await page(t);
  await begin();
  assert(el("watch").hidden);
  cell(30).click();
  cell(25).click();
  assert(cell(25).classList.contains("clash"));
  assert(el("watch").hidden);
  const events = [
    [0, 30, 25, 3, 56, 1],
    [1, 51, 56, 4, -1, -1],
  ];
  const end = {
    ...base,
    setup: false,
    opening: base.cells,
    events,
    result: [1, "flag"],
    cells: base.cells.map((x, i) =>
      i === 56 ? -13 : i === 1 ? -12 : [30, 25, 51].includes(i) ? 0 : x
    ),
  };
  await respond("move", end);
  assert(!el("watch").hidden);
  el("watch").click();
  assert(running());
  assert.equal(el("timeline").value, "0");
  assert.equal(cell(30).textContent, "司令");
  assert.equal(cell(1).textContent, "軍");
  tick();
  assert.equal(cell(25).textContent, "");
  assert.equal(cell(1).textContent, "军旗");
  tick();
  assert(!running());
  assert.equal(el("title").textContent, "黑方获胜");
  el("prev").click();
  el("rewind").click();
  assert.equal(el("timeline").value, "0");
  assert.equal(cell(1).textContent, "軍");
  assert.equal(requests.length, 0);
  el("full").click();
  await respond("show", {
    ...end,
    opening: base.cells.map((x, i) => (i === 25 ? -9 : i === 1 ? -12 : i === 51 ? -1 : x)),
  });
  assert.equal(cell(25).textContent, "司令");
  el("full").click();
  assert.equal(cell(25).textContent, "軍");
  el("pause").click();
  tick();
  el("pause").click();
  assert(!running());
  el("finish").click();
  assert.equal(el("title").textContent, "黑方获胜");
  assert.equal(el("history").children.length, 2);
  assert(!el("watch").hidden);
  assert.equal(requests.length, 0);
});
