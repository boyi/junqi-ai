// Run with node --test tests/dashboard.test.cjs and jsdom 24.
const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { JSDOM } = require("jsdom");

const html = readFileSync("junqi/web/index.html", "utf8");
const flush = () => new Promise((resolve) => setImmediate(resolve));

async function page(t, { query = "", models = ["TACTIC-001"], review = false, draw } = {}) {
  const requests = [];
  let tick;
  const dom = new JSDOM(html, {
    url: "http://localhost/junqi/" + query,
    runScripts: "dangerously",
    beforeParse(w) {
      if (draw !== undefined) w.Math.random = () => draw;
      w.setInterval = (cb) => {
        tick = cb;
        return 1;
      };
      w.clearInterval = () => {
        tick = null;
      };
      w.fetch = (url, { body, signal }) =>
        new Promise((resolve, reject) => {
          requests.push({ url, data: JSON.parse(body), signal, resolve, reject });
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
    assert.equal(req.url, query.startsWith("duel-182.html") ? "./182/api" : query.startsWith("duel-180.html") ? "./180/api" : query.startsWith("duel-140.html") ? "./140/api" : query.startsWith("duel-119.html") ? "./119/api" : query.startsWith("duel-114.html") ? "./114/api" : "./api");
    req.resolve({ ok: status === 200, status, json: async () => data });
    await flush();
  }
  await respond("catalog", {
    pieces: "空 工兵 排长 连长 营长 团长 旅长 师长 军长 司令 炸弹 地雷 军旗 暗子".split(" "),
    models,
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
  if (!requests.length && ["duel.html", "duel-114.html", "duel-119.html", "duel-140.html", "duel-180.html", "duel-182.html"].includes(query)) return { el, requests };
  const initial = requests[0].data;
  if (!review) {
    assert.equal(requests[0].data.model, el("model").value);
    await respond("new", base);
  }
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
  return { el, cell, respond, requests, initial, base, begin, tick: () => tick(), running: () => !!tick };
}

test("links open a recorded decision in the requested private view without creating a match", async (t) => {
  const { el, requests, respond, base } = await page(t, {
    query: "?log=demo&game=5&step=34&side=1&reveal=1",
    models: ["TACTIC-001", "TACTIC-003"],
    review: true,
  });
  assert.equal(requests.length, 1);
  assert.deepEqual(requests[0].data, {
    op: "review",
    log: "demo",
    game: 5,
    ply: 33,
    side: 1,
    model: "TACTIC-003",
    reveal: false,
  });
  const { token, ...frame } = base;
  await respond("review", { ...frame, side: 1, setup: false, choices: [], total: 35 });
  assert.equal(el("logs").hidden, false);
  el("live").click();
  assert.equal(requests[0].data.model, "TACTIC-003");
  await respond("new", base);
  assert.equal(el("logs").hidden, true);
});

test("unknown logs open a normal game with the preferred available model", async (t) => {
  const { el } = await page(t, { query: "?log=other", models: ["TACTIC-001", "TACTIC-003"] });
  assert.equal(el("model").value, "TACTIC-003");
});

test("008 stays available on older servers and consent applies to one game only", async (t) => {
  const { el, requests, respond, base } = await page(t, {
    models: ["TACTIC-005", "TACTIC-006", "TACTIC-007", "TACTIC-008", "rule"],
  });
  assert.equal(el("model").value, "TACTIC-008");
  assert.equal(el("invite").hidden, false);
  assert.equal(el("challenge").hidden, true);
  assert.equal(el("volunteer").checked, false);
  el("volunteer").checked = true;
  el("begin").click();
  assert.equal(requests[0].data.volunteer, true);
  assert.match(requests[0].data.participant, /^[0-9a-f]{32}$/);
  await respond("begin", { ...base, setup: false });
  assert.equal(el("study").hidden, true);
  el("new").click();
  await respond("new", base);
  assert.equal(el("volunteer").checked, false);
  el("begin").click();
  assert.equal(requests[0].data.participant, undefined);
  assert.equal(requests[0].data.volunteer, undefined);
});

test("experimental challengers are optional and the home page still prefers 016", async (t) => {
  const models = ["TACTIC-062", "TACTIC-061", "TACTIC-051", "TACTIC-045", "TACTIC-044", "TACTIC-039", "TACTIC-037", "TACTIC-035", "TACTIC-020", "TACTIC-008", "TACTIC-009", "TACTIC-010", "TACTIC-012", "TACTIC-014", "TACTIC-016", "rule"];
  const home = await page(t, { models });
  assert.equal(home.initial.model, "TACTIC-016");
  assert.equal(home.el("invite").getAttribute("href"), "?challenge=016");
  const missing = await page(t, {
    models: models.filter((m) => m !== "TACTIC-020"), query: "?challenge=020&volunteer=true",
  });
  assert.equal(missing.initial.model, "TACTIC-016");
  assert.equal(missing.el("volunteer").checked, false);
  assert.equal(missing.el("challenge").hidden, true);
  const old = models.filter((m) => m !== "TACTIC-016");
  const previous = await page(t, { models: old, query: "?challenge=016&volunteer=true" });
  assert.equal(previous.initial.model, "TACTIC-014");
  assert.equal(previous.el("invite").getAttribute("href"), "?challenge=014");
  assert.equal(previous.el("volunteer").checked, false);
  assert.equal(previous.el("challenge").hidden, true);
  const bundled = old.filter((m) => m !== "TACTIC-014");
  const fallback = await page(t, { models: bundled, query: "?challenge=014&volunteer=true" });
  assert.equal(fallback.initial.model, "TACTIC-012");
  assert.equal(fallback.el("invite").getAttribute("href"), "?challenge=012");
  assert.equal(fallback.el("challenge").hidden, true);
  assert.equal(fallback.el("volunteer").checked, false);
  const legacy = await page(t, { models: bundled.filter((m) => m !== "TACTIC-012") });
  assert.equal(legacy.initial.model, "TACTIC-010");
  assert.equal(legacy.el("invite").getAttribute("href"), "?challenge=010");
  assert.equal(home.el("volunteer").checked, false);
  assert.equal(home.el("trial").hidden, false);
  assert.equal(home.el("trial").getAttribute("href"), "?challenge=062");
  assert.equal(home.el("trial").textContent, "挑战 062 · 随机先手");
  for (const tag of ["061", "051"]) {
    const older = await page(t, {
      models: ["TACTIC-016", "TACTIC-" + tag], query: "?challenge=062&volunteer=true",
    });
    assert.equal(older.initial.model, "TACTIC-016");
    assert.equal(older.el("trial").getAttribute("href"), "?challenge=" + tag);
    assert.equal(older.el("volunteer").checked, false);
  }
  const previous045 = await page(t, {
    models: ["TACTIC-016", "TACTIC-045"], query: "?challenge=051&volunteer=true",
  });
  assert.equal(previous045.initial.model, "TACTIC-016");
  assert.equal(previous045.el("trial").getAttribute("href"), "?challenge=045");
  assert.equal(previous045.el("volunteer").checked, false);
  const previous044 = await page(t, { models: ["TACTIC-016", "TACTIC-044"], query: "?challenge=045" });
  assert.equal(previous044.initial.model, "TACTIC-016");
  assert.equal(previous044.el("trial").getAttribute("href"), "?challenge=044");
  assert.equal(previous044.el("volunteer").checked, false);
  const previous039 = await page(t, { models: ["TACTIC-016", "TACTIC-039"], query: "?challenge=044" });
  assert.equal(previous039.initial.model, "TACTIC-016");
  assert.equal(previous039.el("trial").getAttribute("href"), "?challenge=039");
  assert.equal(previous039.el("volunteer").checked, false);
  const previousTrial = await page(t, { models: ["TACTIC-016", "TACTIC-037"], query: "?challenge=039" });
  assert.equal(previousTrial.initial.model, "TACTIC-016");
  assert.equal(previousTrial.el("trial").getAttribute("href"), "?challenge=037");
  assert.equal(previousTrial.el("volunteer").checked, false);
  const oldTrial = await page(t, { models: ["TACTIC-016", "TACTIC-035"], query: "?challenge=037" });
  assert.equal(oldTrial.initial.model, "TACTIC-016");
  assert.equal(oldTrial.el("trial").getAttribute("href"), "?challenge=035");
  assert.equal(oldTrial.el("volunteer").checked, false);
  const noTrial = await page(t, { models: ["TACTIC-016"] });
  assert.equal(noTrial.el("trial").hidden, true);
  for (const version of ["062", "061", "051", "045", "044", "039", "037", "035", "020", "016", "014", "012", "010", "008"]) {
    const { initial, el, requests, base, respond } = await page(t, {
      models,
      query: "?challenge=" + version + "&volunteer=true&participant=forged",
      draw: 0.8,
    });
    assert.equal(initial.first, 1);
    assert.equal(initial.model, "TACTIC-" + version);
    assert.equal(el("challengeTitle").textContent, "挑战 " + version);
    assert.equal(el("trial").hidden, true);
    assert.equal(el("challenge").hidden, false);
    assert.equal(el("volunteer").checked, false);
    const other = version === "010" ? "008" : "010";
    el("volunteer").checked = true;
    el("model").value = "TACTIC-" + other;
    el("model").onchange();
    assert.equal(requests[0].data.model, "TACTIC-" + other);
    await respond("new", base);
    assert.equal(el("challenge").hidden, true);
    assert.equal(el("invite").hidden, false);
    assert.equal(el("invite").getAttribute("href"), "?challenge=" + other);
    assert.equal(el("volunteer").checked, false);
    el("begin").click();
    assert.equal(requests[0].data.participant, undefined);
    assert.equal(requests[0].data.volunteer, undefined);
    await respond("begin", { ...base, setup: false });
  }
});

test("rematch flips initiative with a fresh setup and fresh consent, even after replay", async (t) => {
  for (const draw of [0.1, 0.9]) {
    const { el, base, requests, initial, respond } = await page(t, {
      models: ["TACTIC-016", "rule"], query: "?challenge=016", draw,
    });
    assert(el("rematch").hidden);
    el("volunteer").checked = true;
    el("begin").click();
    assert.equal(requests[0].data.volunteer, true);
    await respond("begin", {
      ...base, setup: false, result: [1, "flag"], opening: base.cells,
      events: [[1, 51, 56, 4, -1, -1]],
    });
    assert(!el("rematch").hidden);
    el("watch").click();
    assert(el("rematch").hidden);
    el("finish").click();
    assert(!el("rematch").hidden);
    el("rematch").click();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].data.first, 1 - initial.first);
    assert.equal(requests[0].data.side, initial.side);
    assert.equal(requests[0].data.model, initial.model);
    assert.equal(requests[0].data.volunteer, undefined);
    assert.equal(requests[0].data.participant, undefined);
    await respond("new", { ...base, token: "new-game" });
    assert(el("rematch").hidden);
    assert(!el("volunteer").checked);
    el("begin").click();
    assert.equal(requests[0].data.token, "new-game");
    assert.equal(requests[0].data.participant, undefined);
    assert.equal(requests[0].data.volunteer, undefined);
    await respond("begin", { ...base, setup: false });
  }
});

test("a challenge picks initiative but cannot grant consent or submit an identifier", async (t) => {
  for (const [draw, first] of [[0.2, 0], [0.7, 1]]) {
    const { el, initial, requests, respond, base } = await page(t, {
      models: ["TACTIC-007", "TACTIC-008", "rule"],
      query: "?challenge=008&volunteer=true&participant=forged&first=1",
      draw,
    });
    assert.equal(initial.first, first);
    assert.equal(initial.model, "TACTIC-008");
    assert.equal(el("challenge").hidden, false);
    assert.equal(el("invite").hidden, true);
    assert.equal(el("volunteer").checked, false);
    assert.equal(el("model").ownerDocument.defaultView.localStorage.length, 0);
    el("first").value = String(1 - first);
    el("first").onchange();
    assert.equal(requests[0].data.first, 1 - first);
    await respond("new", base);
    el("begin").click();
    assert.equal(requests[0].data.volunteer, undefined);
    assert.equal(requests[0].data.participant, undefined);
    await respond("begin", { ...base, setup: false });
    assert.equal(el("challenge").hidden, true);
  }
});

test("a challenge falls back without enrollment on older servers", async (t) => {
  const { el, initial } = await page(t, {
    models: ["TACTIC-006", "TACTIC-007"],
    query: "?challenge=008",
    draw: 0.7,
  });
  assert.equal(initial.model, "TACTIC-007");
  assert.equal(initial.first, 0);
  assert.equal(el("invite").hidden, true);
  assert.equal(el("challenge").hidden, true);
  assert.equal(el("volunteer").checked, false);
});

test("005 is preferred without 006 while older models remain selectable", async (t) => {
  const { el, requests } = await page(t, {
    models: ["TACTIC-001", "TACTIC-003", "TACTIC-004", "TACTIC-005", "rule"],
  });
  assert.equal(el("model").value, "TACTIC-005");
  el("model").value = "TACTIC-004";
  el("model").onchange();
  assert.equal(requests[0].data.model, "TACTIC-004");
});

test("004 is preferred without 005", async (t) => {
  const { el, requests } = await page(t, {
    models: ["TACTIC-001", "TACTIC-003", "TACTIC-004", "rule"],
  });
  assert.equal(el("model").value, "TACTIC-004");
  el("model").value = "TACTIC-003";
  el("model").onchange();
  assert.equal(requests[0].data.model, "TACTIC-003");
});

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
  assert.equal(cell(1).textContent, "？");
  tick();
  assert.equal(cell(25).textContent, "");
  assert.equal(cell(1).textContent, "军旗");
  tick();
  assert(!running());
  assert.equal(el("title").textContent, "黑方获胜");
  el("prev").click();
  el("rewind").click();
  assert.equal(el("timeline").value, "0");
  assert.equal(cell(1).textContent, "？");
  assert.equal(requests.length, 0);
  el("full").click();
  await respond("show", {
    ...end,
    opening: base.cells.map((x, i) => (i === 25 ? -9 : i === 1 ? -12 : i === 51 ? -1 : x)),
  });
  assert.equal(cell(25).textContent, "司令");
  el("full").click();
  assert.equal(cell(25).textContent, "？");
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


test("only a mobile challenge moves the original voluntary checkbox above the board", async (t) => {
  const models = ["TACTIC-016", "TACTIC-061", "rule"];
  for (const query of ["", "?challenge=061&volunteer=true"]) {
    const { el, requests, respond, base } = await page(t, { query, models });
    const input = el("volunteer");
    const w = input.ownerDocument.defaultView;
    const resize = (width) => {
      w.innerWidth = width;
      w.dispatchEvent(new w.Event("resize"));
      assert.equal(el("volunteer"), input);
      assert.equal(input.ownerDocument.querySelectorAll("#volunteer").length, 1);
    };
    resize(390);
    assert.equal(el("mobileStudy").hidden, !query);
    assert.equal(el("mobileStudy").contains(input), !!query);
    assert(!input.checked);
    input.checked = true;
    resize(1250);
    assert(el("mobileStudy").hidden);
    assert.equal(el("study").nextElementSibling, el("play"));
    assert(input.checked);
    resize(320);
    assert(input.checked);
    input.checked = false;
    el("begin").click();
    assert.equal(requests[0].data.volunteer, undefined);
    assert.equal(requests[0].data.participant, undefined);
    await respond("begin", { ...base, setup: false });
    assert(el("mobileStudy").hidden);
    assert(el("study").hidden);
  }
});

const duelModels = ["TACTIC-016", "TACTIC-061", "TACTIC-062"];

test("duel swaps player colour and initiative together and keeps consent local to one game", async (t) => {
  const { el, initial, requests, respond, base } = await page(t, {
    models: duelModels, query: "duel.html?volunteer=true&participant=forged&challenge=062",
  });
  const win = el("guest").ownerDocument.defaultView;
  assert.equal(initial.model, "TACTIC-061");
  assert.equal(win.localStorage.length, 0);
  assert.equal(el("duelPanel").hidden, false);
  assert.match(el("disclosure").textContent, /未加密/);
  assert.equal(el("duelEntry").hidden, false);
  el("join").click();
  el("guest").click();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].data.volunteer, true);
  assert.match(requests[0].data.participant, /^[a-f0-9]{32}$/);
  assert.equal(requests[0].data.participant, win.localStorage.getItem("junqi-volunteer"));
  const end = { ...base, side: initial.side, setup: false, result: [initial.side, "flag"], opening: base.cells };
  await respond("begin", end);
  assert.match(el("duelNote").textContent, /已记录/);
  assert.equal(el("points").textContent, "1 比 0");
  assert.equal(el("rematch").hidden, false);
  for (const failure of [true, false]) {
    el("rematch").click();
    const req = requests[0].data;
    assert.equal(req.side, 1 - initial.side);
    assert.equal(req.first, initial.first);
    assert(!("participant" in req || "volunteer" in req));
    if (failure) {
      await respond("new", { error: "重试" }, 400);
      assert.equal(el("duelRound").textContent, "第一局");
    } else await respond("new", { ...base, side: req.side, token: "next" });
    assert.equal(el("points").textContent, "1 比 0");
  }
  assert.equal(el("duelRound").textContent, "第二局");
  assert.equal(el("duelEntry").hidden, false);
  el("guest").click();
  assert(!("participant" in requests[0].data || "volunteer" in requests[0].data));
  assert.equal(requests[0].data.token, "next");
  await respond("begin", { ...end, side: 1 - initial.side, result: [2, "quiet"] });
  assert.equal(el("points").textContent, "1.5 比 0.5");
  assert.match(el("duelNote").textContent, /未参加/);
  assert.equal(el("duelRound").textContent, "两局结束");
  el("watch").click();
  assert.equal(el("play").hidden, true);
  assert.equal(el("points").textContent, "1.5 比 0.5");
  el("finish").click();
  el("rematch").click();
  await respond("new", base);
  assert.equal(el("points").textContent, "0 比 0");
  assert.equal(el("duelRound").textContent, "第一局");
});

test("duel offers guest play if storage is unavailable without silently changing consent", async (t) => {
  const { el, requests, respond, base } = await page(t, { models: duelModels, query: "?duel=061" });
  const win = el("join").ownerDocument.defaultView;
  Object.defineProperty(win, "localStorage", { get() { throw Error("disabled"); } });
  el("join").click();
  assert.equal(requests.length, 0);
  assert.match(el("duelNote").textContent, /无法保存/);
  el("guest").click();
  assert(!("participant" in requests[0].data || "volunteer" in requests[0].data));
  await respond("begin", { ...base, setup: false });
  assert.match(el("duelNote").textContent, /未参加/);
  assert.equal(el("duelEntry").hidden, true);
  win.confirm = () => false;
  el("new").click();
  assert.equal(requests.length, 0);
});

test("duel reads back uncertain writes before allowing a new choice and reports record failure", async (t) => {
  const { el, requests, respond, base } = await page(t, { models: duelModels, query: "duel.html" });
  el("join").click();
  requests.shift().reject(Error("timeout"));
  await flush();
  assert.deepEqual(requests[0].data, { op: "show", token: "match" });
  requests.shift().reject(Error("timeout"));
  await flush();
  assert.equal(el("duelEntry").hidden, true);
  assert.match(el("duelNote").textContent, /未确认/);
  el("join").click();
  el("guest").click();
  assert.equal(requests.length, 0);
  el("sync").click();
  await respond("show", { ...base, setup: false, record_error: true });
  assert.equal(el("duelEntry").hidden, true);
  assert.match(el("duelNote").textContent, /未能完整记录/);
});

test("duel does not substitute a different opponent when 061 is missing", async (t) => {
  const { el, requests } = await page(t, { query: "duel.html", models: ["rule"] });
  assert.equal(requests.length, 0);
  assert.equal(el("duelPanel").hidden, true);
  assert.match(el("notice").textContent, /没有 061/);
});

for (const version of ["114", "119", "140", "180", "182"]) {
  test(`${version} keeps a separate browser ID and offers a fresh choice on the return leg`, async (t) => {
    const { el, requests, respond, base, initial } = await page(t, {
      query: `duel-${version}.html?duel=061&volunteer=true`, models: [...duelModels, `TACTIC-${version}`],
    });
    assert.equal(initial.model, `TACTIC-${version}`);
    assert.equal(el("duelOpponent").textContent, version);
    assert.equal(el("examples140").hidden, version !== "140");
    const store = el("guest").ownerDocument.defaultView.localStorage;
    assert.equal(store.length, 0);
    const old = "b".repeat(32);
    store.setItem("junqi-volunteer", old);
    const other = version === "119" ? "114" : "119";
    store.setItem("junqi-volunteer-" + other, old);
    el("join").click();
    assert.equal(requests[0].data.volunteer, true);
    assert.equal(requests[0].data.participant, store.getItem(`junqi-volunteer-${version}`));
    assert.notEqual(requests[0].data.participant, old);
    assert.equal(store.getItem("junqi-volunteer"), old);
    const end = { ...base, side: initial.side, setup: false, result: [initial.side, "flag"], opening: base.cells };
    await respond("begin", end);
    assert.equal(el("rematch").hidden, false);
    el("rematch").click();
    assert.equal(requests[0].data.side, 1 - initial.side);
    assert.equal(requests[0].data.first, initial.first);
    assert.equal(requests[0].data.model, `TACTIC-${version}`);
    await respond("new", { ...base, side: 1 - initial.side, token: "other" });
    el("guest").click();
    assert(!("participant" in requests[0].data || "volunteer" in requests[0].data));
    await respond("begin", { ...base, setup: false });
    assert.match(el("duelNote").textContent, /未参加/);
  });

  test(`${version} cannot fall back to 061`, async (t) => {
    const { el, requests } = await page(t, { query: `duel-${version}.html`, models: duelModels });
    assert.equal(requests.length, 0);
    assert.match(el("notice").textContent, new RegExp(`没有 ${version}`));
  });
}

test("blocked side loses the full point even when two games finish level", async (t) => {
  const { el, initial, respond, base } = await page(t, { query: "duel.html", models: duelModels });
  const side = initial.side, turn = 1 - side;
  const loser = turn ? "黑方" : "红方";
  const winner = side ? "黑方" : "红方";
  el("guest").click();
  const game = { ...base, side, setup: false, result: [side, "blocked"], turn, quiet: 70 };
  await respond("begin", game);
  assert.equal(el("points").textContent, "1 比 0");
  assert.equal(el("title").textContent, loser + "困毙，" + winner + "获胜");
  assert.match(el("hint").textContent, /判负/);
  el("rematch").click();
  await respond("new", { ...base, side: turn });
  el("guest").click();
  await respond("begin", { ...game, side: turn });
  assert.equal(el("points").textContent, "1 比 1");
  assert.match(el("duelSeat").textContent, /困毙，.*获胜.*两局总分持平/);
  assert.doesNotMatch(el("title").textContent, /和棋/);
});

test("carry the player's setup across sides and voluntary games, shuffle only on request", async (t) => {
  const { el, initial, respond, requests, base } = await page(t, { query: "duel.html", models: duelModels });
  const own = [4,9,2,1,1,10,0,7,0,10,8,1,0,5,3,3,0,5,0,6,11,6,2,11,4,2,3,11,12,7];
  const cells = side => {
    const board = own.slice().reverse().map(x => x ? -13 : 0).concat(own);
    return side ? board.reverse() : board;
  };
  const side = initial.side;
  el("new").click();
  assert.equal(requests[0].data.formation, undefined);
  await respond("new", { ...base, side, cells: cells(side) });
  const storage = el("join").ownerDocument.defaultView.localStorage;
  assert.deepEqual(JSON.parse(storage.getItem("junqi-formation-v1")), own);
  assert.equal(storage.getItem("junqi-volunteer"), null);
  el("join").click();
  assert.equal(requests[0].data.token, base.token);
  assert.equal(requests[0].data.volunteer, true);
  await respond("begin", { ...base, side, setup: false, result: [side, "flag"] });
  el("rematch").click();
  assert.deepEqual(requests[0].data.formation, own);
  assert.equal(requests[0].data.side, 1 - side);
  assert.equal(requests[0].data.volunteer, undefined);
  await respond("new", { ...base, side: 1 - side, cells: cells(1 - side) });
  assert.equal(el("duelEntry").hidden, false);
  el("new").click();
  assert.equal(requests[0].data.formation, undefined);
});

test("enemy clues follow the survivor, get stronger and disappear on mutual loss in replay", async (t) => {
  const { el, cell, base, respond, tick } = await page(t);
  const opening = base.cells.slice();
  opening[30] = 3;
  opening[31] = 6;
  opening[32] = 10;
  const events = [
    [0,30,25,2], [1,25,30,0], [0,31,30,2], [1,30,31,0], [0,32,31,3],
  ].map(e => [...e, -1, -1]);
  el("begin").click();
  await respond("begin", { ...base, setup: false, opening, events, result: [1,"blocked"] });
  el("watch").click();
  assert.equal(cell(25).textContent, "？");
  tick();
  assert.equal(cell(25).textContent, "营长+");
  tick();
  assert.equal(cell(25).textContent, "");
  assert.match(cell(30).title, /至少营长/);
  tick();
  assert.equal(cell(30).textContent, "师长+");
  tick();
  assert.equal(cell(31).textContent, "师长+");
  tick();
  assert.equal(cell(31).textContent, "");
  assert.equal(cell(31).classList.contains("clue"), false);
  el("rewind").click();
  assert.equal(cell(25).textContent, "？");
});

test("surviving attacker and stationary rear defender use only current public evidence", async (t) => {
  const { el, cell, base, respond } = await page(t);
  const cells = base.cells.slice();
  cells[31] = -13;
  cells[25] = cells[30] = 0;
  const events = [[1,25,31,1,-1,-1], [0,30,1,2,-1,-1]];
  el("begin").click();
  await respond("begin", { ...base, setup: false, cells, events,
    beliefs: {31:[4,5,6,7,8,9], 1:[11], 51:[8]} });
  assert.equal(cell(31).textContent, "营长+");
  assert.equal(cell(1).textContent, "地雷");
  assert.equal(cell(51).textContent, "？");
});

test("a stationary defender that could be a mine is not called an officer", async (t) => {
  const { el, cell, base, respond } = await page(t);
  el("begin").click();
  await respond("begin", { ...base, setup: false, events: [[0,31,1,2,-1,-1]], beliefs: {1:[4,5,6,7,8,9,11]} });
  assert.match(cell(1).title, /至少营长.*地雷/);
  assert.equal(cell(1).textContent, "营+或雷");
});
test("starting while a setup piece is selected animates the computer's first turn without resync", async (t) => {
  const { el, cell, base, respond, requests } = await page(t);
  const w = el("board").ownerDocument.defaultView;
  Object.defineProperty(w.document, "hidden", { value: false });
  const animations = [];
  w.Element.prototype.animate = function (_, options) {
    animations.push([this, options.duration]);
    return { finished: Promise.resolve(), cancel() {} };
  };
  const later = w.setTimeout.bind(w);
  w.setTimeout = (fn, delay) => delay === 260 ? w.queueMicrotask(fn) : later(fn, delay);
  cell(30).click();
  assert.ok(cell(30).classList.contains("selected"));
  el("begin").click();
  const cells = base.cells.slice();
  cells[25] = 0;
  cells[26] = -13;
  await respond("begin", { ...base, setup: false, cells, events: [[1,25,26,0,-1,-1]] });
  assert.equal(requests.length, 0);
  assert.equal(animations.length, 1);
  assert.equal(animations[0][0], cell(25));
  assert.ok(animations[0][1] >= 630);
  assert.equal(el("board").getAttribute("aria-busy"), "false");
  assert.equal(cell(26).textContent, "？");
});

for (const ranks of [[1, 3], [3, 1]]) {
  test("replay remembers that an engineer ruled out a mine in order " + ranks, async (t) => {
    const { el, cell, base, respond, tick } = await page(t);
    const opening = base.cells.slice();
    [opening[30], opening[31]] = ranks;
    const events = [[0,30,1,2,-1,-1], [1,25,26,0,-1,-1], [0,31,1,2,-1,-1]];
    el("begin").click();
    await respond("begin", { ...base, setup: false, opening, events, turn: 1, result: [0,"blocked"] });
    el("watch").click();
    tick();
    assert.equal(cell(1).textContent, ranks[0] === 1 ? "排长+" : "营+或雷");
    tick();
    tick();
    assert.equal(cell(1).textContent, "营长+");
    assert.doesNotMatch(cell(1).title, /雷/);
  });
}
function slowFlights(el) {
  const w = el("board").ownerDocument.defaultView;
  Object.defineProperty(w.document, "hidden", { value: false });
  const flights = [];
  w.Element.prototype.animate = function () {
    const entry = { node: this };
    entry.finished = new Promise(resolve => { entry.cancel = resolve; });
    flights.push(entry);
    return entry;
  };
  return flights;
}

test("step controls track the destination while a move is in flight", async (t) => {
  const { el, respond, cell, base } = await page(t);
  el("begin").click();
  const events = [[0,30,35,0,-1,-1], [1,25,26,0,-1,-1], [0,35,40,0,-1,-1]];
  await respond("begin", { ...base, setup: false, opening: base.cells, events, result: [1,"flag"] });
  const flights = slowFlights(el);
  el("watch").click();
  el("next").click();
  assert.equal(el("timeline").value, "1");
  assert.equal(el("prev").disabled, false);
  el("next").click();
  assert.equal(el("timeline").value, "2");
  assert.equal(flights.length, 2);
  assert.equal(cell(35).textContent, "司令");
  el("prev").click();
  await flush();
  assert.equal(el("timeline").value, "1");
  assert.equal(cell(25).textContent, "？");
  assert.equal(el("history").children.length, 1);
  el("prev").click();
  assert.equal(cell(30).textContent, "司令");
});

test("entering another game at ply one never animates from the live board", async (t) => {
  const { el, respond, requests, base, begin } = await page(t);
  await begin();
  const flights = slowFlights(el);
  el("step").value = 2;
  el("review").click();
  assert.equal(requests[0].data.ply, 1);
  const events = [[0,30,35,0,-1,-1]];
  const { token, ...frame } = base;
  await respond("review", { ...frame, setup: false, choices: [], total: 3, events });
  assert.equal(flights.length, 0);
  el("live").click();
  el("review").click();
  assert.equal(requests.length, 0);
  assert.equal(flights.length, 0);
  el("next").click();
  await respond("review", { ...frame, setup: false, choices: [], total: 3, events: [...events, [1,25,26,0,-1,-1]] });
  assert.equal(flights.length, 1);
  el("live").click();
  await flush();
  assert.equal(el("history").children.length, 0);
});
