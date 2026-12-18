/*
 * The story page's animated maps. Each map replays one run round by round from its own record: tubes thicken
 * and thin, food streams along them as moving dots (more dots on busier tubes), a tube that dies flashes red and
 * fades, and a city left with no way to the food is ringed in red. Maps in one set share one clock, so two runs
 * side by side reach the same round together. A set plays itself while it is on screen and pauses when it leaves.
 *
 * The data is in <script id="nm-data" type="application/json">, written by site/anim_data.py.
 */
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("nm-data").textContent);
  var REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var DISH = "#1d2326", COAST = "#3f5f6f", WATER = "#5f8aa0", CITY = "#f4f1e8", INK = "#e8e4d8";
  var CUT = "#ef6a52", JOIN = "#7fd18b";
  var RAMP = [[90, 67, 20], [140, 101, 22], [196, 141, 30], [234, 182, 44], [255, 229, 138]];
  var START_HOLD = 1.2, END_HOLD = 4.0;

  function ramp(x) {
    x = Math.max(0, Math.min(1, x)) * (RAMP.length - 1);
    var i = Math.min(RAMP.length - 2, Math.floor(x)), u = x - i, a = RAMP[i], b = RAMP[i + 1];
    return "rgb(" + Math.round(a[0] + (b[0] - a[0]) * u) + "," + Math.round(a[1] + (b[1] - a[1]) * u) + "," +
      Math.round(a[2] + (b[2] - a[2]) * u) + ")";
  }
  function ease(u) { return u * u * (3 - 2 * u); }

  // A small fixed random sequence, so every viewer sees the same dots.
  function rand(seed) { var x = Math.sin(seed * 12.9898) * 43758.5453; return x - Math.floor(x); }

  function MapView(canvas, run) {
    this.canvas = canvas;
    this.run = run;
    this.ctx = canvas.getContext("2d");
    this.firstNew = run.branch ? run.tubes.length - 9 : run.tubes.length;
    this.food = {};
    var food = this.food;
    (run.foodTubes || []).forEach(function (k) { food[k] = true; });
    var focus = run.branch ? run.points.filter(function (p, i) { return i >= 33 || i === 23; }) : run.points;
    var xs = focus.map(function (p) { return p[0]; }), ys = focus.map(function (p) { return p[1]; });
    var pad = run.branch ? 0.16 : 0.07;
    this.box = {x0: Math.min.apply(null, xs) - pad, x1: Math.max.apply(null, xs) + pad * 1.6,
                y0: Math.min.apply(null, ys) - pad, y1: Math.max.apply(null, ys) + pad};
    this.aspect = (this.box.y1 - this.box.y0) / (this.box.x1 - this.box.x0);
    this.dots = run.tubes.map(function (t, k) {
      var out = [];
      for (var j = 0; j < 9; j++) { out.push({phase: rand(k * 31 + j * 7 + 1), back: rand(k * 17 + j * 3 + 2) < 0.5}); }
      return out;
    });
    // The place a board reader has picked (its tubes stay lit), and the neighbour whose message line is pointed at.
    this.focus = null;
    this.hoverTo = null;
    this.resize();
  }
  MapView.prototype.placeName = function (i) {
    var name = DATA.cityNames[i];
    if (i >= 33) { return "place " + i; }
    return name ? name + " (city " + i + ")" : "city " + i;
  };
  MapView.prototype.nearest = function (x, y) {
    var best = null, bestD = 18;
    for (var i = 0; i < this.run.points.length; i++) {
      var p = this.px(this.run.points[i][0], this.run.points[i][1]), d = Math.hypot(p[0] - x, p[1] - y);
      if (d < bestD) { best = i; bestD = d; }
    }
    return best;
  };
  MapView.prototype.resize = function () {
    var w = this.canvas.parentNode.clientWidth || 320, h = Math.round(w * this.aspect);
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.style.height = h + "px";
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.w = w; this.h = h; this.dpr = dpr;
    this.unit = Math.min(1.45, w / 340);
    this.text = Math.max(0.95, Math.min(1.15, w / 340)) * (window.NM_TEXT || 1);
  };
  MapView.prototype.px = function (x, y) {
    var b = this.box;
    return [(x - b.x0) / (b.x1 - b.x0) * this.w, (b.y1 - y) / (b.y1 - b.y0) * this.h];
  };
  MapView.prototype.rounds = function () { return this.run.rounds.length - 1; };
  MapView.prototype.at = function (r) {
    var last = this.rounds();
    if (r >= last) { return {a: this.run.rounds[last], b: this.run.rounds[last], u: 0, k: last}; }
    var k = Math.floor(r);
    return {a: this.run.rounds[k], b: this.run.rounds[k + 1], u: ease(r - k), k: k};
  };
  MapView.prototype.draw = function (r, clock) {
    var c = this.ctx, run = this.run, s = this.unit, self = this, st = this.at(r);
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.fillStyle = DISH;
    c.fillRect(0, 0, this.w, this.h);
    c.lineJoin = "round"; c.lineCap = "round";
    c.strokeStyle = COAST; c.lineWidth = 0.9;
    DATA.coast.forEach(function (piece) {
      c.beginPath();
      for (var i = 0; i < piece.length; i += 2) {
        var p = self.px(piece[i], piece[i + 1]);
        if (i === 0) { c.moveTo(p[0], p[1]); } else { c.lineTo(p[0], p[1]); }
      }
      c.stroke();
    });
    c.font = "italic " + Math.round(10.5 * this.text) + "px Georgia, serif";
    c.fillStyle = WATER; c.textAlign = "center";
    DATA.water.forEach(function (wl) { var p = self.px(wl.x, wl.y); c.fillText(wl.name, p[0], p[1]); });

    // Tubes, thinnest first so the busy trunks sit on top.
    var order = run.tubes.map(function (t, k) { return k; });
    order.sort(function (i, j) { return (st.a.w[i] + st.b.w[i]) - (st.a.w[j] + st.b.w[j]); });
    var live = [];
    var focus = this.focus, neighbours = {};
    order.forEach(function (k) {
      var wa = st.a.w[k] / 255, wb = st.b.w[k] / 255, t = run.tubes[k];
      if (wa === 0 && wb === 0) { c.globalAlpha = 1; return; }
      var p = self.px(run.points[t[0]][0], run.points[t[0]][1]), q = self.px(run.points[t[1]][0], run.points[t[1]][1]);
      var w = wa + (wb - wa) * st.u;
      var mine = focus === null || t[0] === focus || t[1] === focus, base = mine ? 1 : 0.2;
      if (focus !== null && mine) { neighbours[t[0] === focus ? t[1] : t[0]] = true; }
      c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]);
      if (focus !== null && mine && self.hoverTo !== null && (t[0] === self.hoverTo || t[1] === self.hoverTo)) {
        c.globalAlpha = 0.9; c.strokeStyle = "#ffffff"; c.lineWidth = (6 + 4.6 * w) * s; c.stroke();
      }
      c.globalAlpha = base;
      if (k < self.firstNew && run.branch && !mine) {
        c.globalAlpha = 0.12;
        c.strokeStyle = ramp(w); c.lineWidth = (0.6 + 4.6 * Math.max(w, wa)) * s;
        c.stroke(); c.globalAlpha = 1;
        return;
      }
      if (k < self.firstNew && run.branch) {
        c.globalAlpha = (focus === null ? 0.3 : 0.8) * (wb === 0 ? 1 - st.u : (wa === 0 ? st.u : 1));
        c.strokeStyle = ramp(w); c.lineWidth = (0.6 + 4.6 * Math.max(w, wa)) * s;
        c.stroke(); c.globalAlpha = 1;
        return;
      }
      if (wa > 0 && wb === 0) {
        // Dying this round: a red flash that fades out.
        c.globalAlpha = base * (1 - st.u);
        c.strokeStyle = CUT; c.lineWidth = (1.2 + 3.4 * Math.max(wa, 0.35)) * s;
        c.stroke(); c.globalAlpha = 1;
        return;
      }
      if (wa === 0 && wb > 0) {
        // Built this round: grows in from nothing, drawn in green so a new tube is easy to spot.
        c.globalAlpha = base * st.u;
        c.strokeStyle = JOIN; c.lineWidth = (0.8 + 4.2 * w) * s;
        c.stroke(); c.globalAlpha = 1;
        return;
      }
      var lw = (0.6 + 4.6 * w) * s;
      // On a branch map a new tube that leads to no food is waste, drawn red for as long as it stands.
      c.strokeStyle = (run.branch && !self.food[k]) ? CUT : ramp(w); c.lineWidth = lw;
      c.stroke();
      c.globalAlpha = 1;
      var f = (st.a.f[k] + (st.b.f[k] - st.a.f[k]) * st.u) / 255;
      if (f > 0.02 && lw > 2.2 && mine) { live.push([k, p, q, f, lw]); }
    });

    // Food on the move: dots stream both ways along each living tube, more and faster on busier tubes.
    live.forEach(function (it) {
      var k = it[0], p = it[1], q = it[2], f = it[3], lw = it[4];
      var len = Math.hypot(q[0] - p[0], q[1] - p[1]);
      var n = Math.max(1, Math.min(9, Math.round((0.25 + f * f) * 7 * Math.min(1.6, len / (38 * s)))));
      var speed = (22 + 60 * f) * s / Math.max(len, 1);
      for (var j = 0; j < n; j++) {
        var d = self.dots[k][j], u = (d.phase + clock * speed) % 1;
        if (d.back) { u = 1 - u; }
        var x = p[0] + (q[0] - p[0]) * u, y = p[1] + (q[1] - p[1]) * u;
        c.fillStyle = "rgba(29,35,38," + (0.55 + 0.4 * f) + ")";
        c.beginPath(); c.arc(x, y, Math.max(1.1, lw * 0.3), 0, 6.2832); c.fill();
      }
    });

    // Places: cities with food, empty new places as hollow dots, the food city large.
    var row = st.u < 0.5 ? st.a : st.b, empty = {}, cut = {};
    (run.empty || []).forEach(function (i) { empty[i] = true; });
    row.cut.forEach(function (i) { cut[i] = true; });
    run.points.forEach(function (pt, i) {
      var p = self.px(pt[0], pt[1]);
      c.beginPath();
      if (empty[i]) {
        c.arc(p[0], p[1], 2.4 * s, 0, 6.2832); c.fillStyle = DISH; c.fill();
        c.strokeStyle = CITY; c.lineWidth = 1.1; c.stroke();
        return;
      }
      var big = i === row.food || i === run.newFood;
      c.arc(p[0], p[1], (big ? 5.2 : 2.6) * s, 0, 6.2832);
      c.fillStyle = CITY; c.fill();
      c.strokeStyle = DISH; c.lineWidth = 1; c.stroke();
    });

    // The food moving: a ring spreads from the new food city for the first rounds after the move.
    if (run.shift) {
      var since = r - run.shift[0];
      if (since >= 0 && since < 3) {
        var fp = self.px(run.points[run.shift[1]][0], run.points[run.shift[1]][1]);
        for (var w2 = 0; w2 < 2; w2++) {
          var g = ((since + w2 * 0.5) % 1);
          c.beginPath(); c.arc(fp[0], fp[1], (6 + 30 * g) * s, 0, 6.2832);
          c.strokeStyle = "rgba(255,229,138," + (1 - g) + ")"; c.lineWidth = 2 * s; c.stroke();
        }
      }
    }

    // Labels: the named cities, then the warnings, drawn last so nothing covers them.
    c.textAlign = "left";
    c.font = Math.round(10.5 * this.text) + "px ui-monospace, Menlo, monospace";
    var width = this.w;
    function label(text, x, y, colour) {
      var m = c.measureText(text).width;
      if (x + m > width - 4) { x = x - m - 12 * s - 4; }
      c.lineWidth = 3; c.strokeStyle = DISH; c.strokeText(text, x, y);
      c.fillStyle = colour; c.fillText(text, x, y);
    }
    if (focus === null) {
      Object.keys(run.names).forEach(function (i) {
        var p = self.px(run.points[i][0], run.points[i][1]);
        label(run.names[i], p[0] + 6 * s, p[1] - 5 * s, INK);
      });
    } else {
      // The picked place, ringed, and its neighbours by the numbers its message uses.
      Object.keys(neighbours).forEach(function (i) {
        var p = self.px(run.points[i][0], run.points[i][1]);
        label((+i >= 33 ? "place " : "city ") + i, p[0] + 6 * s, p[1] - 5 * s, +i === self.hoverTo ? "#ffffff" : "#f2c230");
      });
      var fp2 = self.px(run.points[focus][0], run.points[focus][1]);
      c.beginPath(); c.arc(fp2[0], fp2[1], 10 * s, 0, 6.2832);
      c.strokeStyle = "#ffffff"; c.lineWidth = 2 * s; c.stroke();
      label(self.placeName(focus), fp2[0] + 13 * s, fp2[1] + 16 * s > self.h - 6 ? fp2[1] - 12 * s : fp2[1] + 16 * s, "#ffffff");
    }
    if (run.newFood !== null && run.newFood !== undefined) {
      var nf = self.px(run.points[run.newFood][0], run.points[run.newFood][1]);
      label("new food", nf[0] + 8 * s, nf[1] + 3 * s, row.joined ? JOIN : INK);
      if (!row.joined) {
        c.beginPath(); c.arc(nf[0], nf[1], 9 * s, 0, 6.2832);
        c.strokeStyle = "rgba(232,228,216,.55)"; c.lineWidth = 1.2; c.stroke();
      }
    }
    var pulse = 0.5 + 0.5 * Math.sin(clock * 5);
    Object.keys(cut).forEach(function (i) {
      var p = self.px(run.points[i][0], run.points[i][1]);
      c.beginPath(); c.arc(p[0], p[1], (9 + 4 * pulse) * s, 0, 6.2832);
      c.strokeStyle = CUT; c.lineWidth = 2 * s; c.stroke();
      label("cut off", p[0] - c.measureText("cut off").width - 16 * s, p[1] + 4 * s, CUT);
    });
  };
  MapView.prototype.status = function (r) {
    var run = this.run, st = this.at(r), row = st.u < 0.5 ? st.a : st.b;
    var tubes = row.w.filter(function (v) { return v > 0; }).length;
    var parts = [tubes + " tubes"];
    if (run.branch) {
      var first = this.firstNew;
      parts = [row.w.filter(function (v, k) { return k >= first && v > 0; }).length + " of 9 new tubes built"];
      parts.push(row.joined ? '<b class="ok">new food reached</b>' : "new food not reached");
      parts.push(row.waste ? '<b class="no">' + row.waste + " tube" + (row.waste === 1 ? "" : "s") +
                 " built toward no food</b>" : "nothing built toward no food");
    } else if (row.cut.length) {
      var names = row.cut.map(function (i) { return run.names[i] || "a city"; });
      parts.push('<b class="no">' + names.join(", ") + " cut off</b>");
    } else if (run.costed) {
      parts.push("cost " + row.cost.toLocaleString("en-US"));
    }
    if (run.shift && r >= run.shift[0]) { parts.push("main food now at " + (run.names[run.shift[1]] || "the new city")); }
    return parts.join(" · ");
  };

  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

  // A message or reply, with each line about one tube marked so pointing at it lights that tube on the map.
  function lines(text) {
    return text.split("\n").map(function (line) {
      var m = /^(?:- )?to (?:city |place )?(\d+)/.exec(line);
      return m ? '<span class="ln" data-to="' + m[1] + '">' + esc(line) + "</span>" : esc(line);
    }).join("\n");
  }

  /*
   * The board reader under a set of maps: for the picked place and the round on screen, the message its agent read
   * off the board and the reply it wrote back, word for word, from the run's own call records (board/<run>.json,
   * loaded when the set first comes on screen).
   */
  function Reader(player, box) {
    var self = this;
    this.player = player;
    this.box = box;
    this.city = parseInt(box.getAttribute("data-city"), 10);
    this.head = box.querySelector(".nm-read-head");
    this.key = null;
    this.loading = false;
    this.cols = Array.prototype.map.call(box.querySelectorAll(".nm-col"), function (col) {
      var run = col.getAttribute("data-run");
      return {run: run, asked: col.querySelector(".nm-asked"), answer: col.querySelector(".nm-answer"),
              cut: col.querySelector(".nm-cut"),
              map: player.maps.filter(function (m) { return m.canvas.getAttribute("data-run") === run; })[0],
              index: null, last: 0};
    });
    this.chips = Array.prototype.slice.call(box.querySelectorAll(".nm-chip"));
    this.chips.forEach(function (chip) {
      chip.addEventListener("click", function () { self.pick(parseInt(chip.getAttribute("data-city"), 10)); });
    });
    player.maps.forEach(function (m) {
      m.focus = self.city;
      m.canvas.style.cursor = "pointer";
      m.canvas.addEventListener("click", function (e) {
        var r = m.canvas.getBoundingClientRect(), i = m.nearest(e.clientX - r.left, e.clientY - r.top);
        if (i !== null) { self.pick(i); }
      });
    });
    function point(e, on) {
      var ln = e.target.closest ? e.target.closest(".ln") : null;
      var to = on && ln ? parseInt(ln.getAttribute("data-to"), 10) : null;
      player.maps.forEach(function (m) { m.hoverTo = to; });
      Array.prototype.forEach.call(box.querySelectorAll(".ln"), function (el) {
        el.classList.toggle("on", to !== null && parseInt(el.getAttribute("data-to"), 10) === to);
      });
      if (!player.playing) { player.render(); }
    }
    box.addEventListener("mouseover", function (e) { point(e, true); });
    box.addEventListener("mouseout", function (e) { point(e, false); });
    box.addEventListener("click", function (e) { if (e.target.closest && e.target.closest(".ln")) { point(e, true); } });
    this.mark();
  }
  Reader.prototype.mark = function () {
    var city = this.city;
    this.chips.forEach(function (chip) {
      chip.setAttribute("aria-pressed", String(parseInt(chip.getAttribute("data-city"), 10) === city));
    });
  };
  // Each run's messages come as a small script (board/<run>.js), which a browser loads even from a local file.
  function loadBoard(run, done, failed) {
    window.NM_BOARD = window.NM_BOARD || {};
    if (window.NM_BOARD[run]) { done(window.NM_BOARD[run]); return; }
    var tag = document.createElement("script");
    tag.src = "board/" + run + ".js";
    tag.onload = function () { if (window.NM_BOARD[run]) { done(window.NM_BOARD[run]); } else { failed(); } };
    tag.onerror = failed;
    document.head.appendChild(tag);
  }
  Reader.prototype.load = function () {
    if (this.loading) { return; }
    this.loading = true;
    var self = this;
    this.cols.forEach(function (col) {
      if (!col.asked) { return; }
      loadBoard(col.run, function (d) {
        var index = {};
        d.rows.forEach(function (row) { index[row[0] + "|" + row[1]] = row; col.last = Math.max(col.last, row[1]); });
        col.index = index;
        self.key = null;
        self.player.render();
      }, function () {
        col.asked.textContent = "The messages could not be loaded.";
      });
    });
  };
  Reader.prototype.pick = function (city) {
    this.city = city;
    this.player.maps.forEach(function (m) { m.focus = city; m.hoverTo = null; });
    this.player.userPaused = true;
    this.player.pause();
    this.key = null;
    this.mark();
    this.player.render();
  };
  Reader.prototype.update = function (r) {
    var k = Math.max(1, Math.min(this.player.last, Math.floor(r + 1e-9) + 1)), city = this.city;
    if (this.key === city + "|" + k) { return; }
    this.key = city + "|" + k;
    var who = this.player.maps[0].placeName(city);
    this.head.textContent = "Going into round " + k + ": what " + who + " read off the board, and what it wrote back";
    this.cols.forEach(function (col) {
      if (!col.asked) { return; }
      if (!col.index) { col.asked.textContent = "Loading the messages…"; col.answer.textContent = ""; return; }
      var kk = Math.min(k, col.last), row = col.index[city + "|" + kk], note = "";
      if (!row) {
        // No message this round: show the place's last one, and say why nothing came after it.
        for (var back = kk - 1; back >= 1 && !row; back--) { row = col.index[city + "|" + back]; }
        var seen = col.map.run.rounds[Math.min(kk - 1, col.map.run.rounds.length - 1)];
        var alive = col.map.run.tubes.some(function (t, j) { return (t[0] === city || t[1] === city) && seen.w[j] > 0; });
        note = alive ? "No message on record for this place in this round." :
          "Cut off. This place has no living tubes left, so the board has nothing more to tell it.";
        if (row) { note += " Its last message, in round " + row[1] + ":"; }
      } else if (kk < k) {
        note = "This run stopped after round " + col.last + ". Its last message:";
      }
      col.cut.hidden = !note;
      col.cut.textContent = note;
      col.asked.innerHTML = row ? lines(row[2]) : "";
      col.answer.innerHTML = row ? lines(row[3] || "(no reply)") +
        (row[4] ? "" : "\n\n(This reply could not be read, so its tubes kept their old thickness.)") : "";
    });
  };

  function Player(set) {
    var self = this;
    this.set = set;
    this.maps = Array.prototype.map.call(set.querySelectorAll("canvas[data-run]"), function (cv) {
      var view = new MapView(cv, DATA.runs[cv.getAttribute("data-run")]);
      view.stat = cv.parentNode.parentNode.querySelector(".nm-stat");
      return view;
    });
    this.last = Math.max.apply(null, this.maps.map(function (m) { return m.rounds(); }));
    this.perRound = parseFloat(set.getAttribute("data-sec") || "0.55");
    this.span = START_HOLD + this.last * this.perRound + END_HOLD;
    this.time = REDUCED ? START_HOLD + this.last * this.perRound : 0;
    this.clock = 0;
    this.playing = false;
    this.userPaused = REDUCED;
    this.visible = false;
    this.btn = set.querySelector(".nm-play");
    Array.prototype.forEach.call(set.querySelectorAll(".nm-step"), function (b) {
      b.addEventListener("click", function () { self.step(parseInt(b.getAttribute("data-step"), 10)); });
    });
    this.range = set.querySelector(".nm-range");
    this.label = set.querySelector(".nm-round");
    this.range.max = String(this.last);
    this.grid = set.querySelector(".nm-grid");
    var box = set.querySelector(".nm-read");
    this.reader = box ? new Reader(this, box) : null;
    this.btn.addEventListener("click", function () {
      if (self.playing) { self.userPaused = true; self.pause(); }
      else { self.userPaused = false; if (self.round() >= self.last) { self.time = 0; } self.play(); }
    });
    this.range.addEventListener("input", function () {
      self.userPaused = true; self.pause();
      self.time = START_HOLD + parseFloat(self.range.value) * self.perRound;
      self.render();
    });
    this.render();
  }
  // Move to the previous or next whole round and stop there, so it can be read.
  Player.prototype.step = function (by) {
    this.userPaused = true;
    this.pause();
    var whole = Math.floor(this.round() + 1e-6) + by;
    whole = Math.max(0, Math.min(this.last, whole));
    this.time = START_HOLD + whole * this.perRound;
    this.render();
  };
  Player.prototype.round = function () {
    return Math.max(0, Math.min(this.last, (this.time - START_HOLD) / this.perRound));
  };
  Player.prototype.render = function () {
    var r = this.round(), clock = this.clock;
    this.maps.forEach(function (m) {
      m.draw(r, clock);
      if (m.stat) { m.stat.innerHTML = m.status(r); }
    });
    if (this.reader) { this.reader.update(r); }
    this.range.value = String(r);
    this.label.textContent = "Round " + Math.floor(r + 1e-9) + " of " + this.last;
    this.btn.textContent = this.playing ? "Pause" : (r >= this.last ? "Replay" : "Play");
    this.btn.setAttribute("aria-label", this.btn.textContent + " the animation");
  };
  Player.prototype.play = function () {
    if (this.playing) { return; }
    this.playing = true;
    var self = this, prev = null;
    function tick(now) {
      if (!self.playing) { return; }
      if (prev !== null) {
        var dt = Math.min(0.1, (now - prev) / 1000);
        self.time += dt; self.clock += dt;
        if (self.time > self.span) { self.time = 0; }
      }
      prev = now;
      self.render();
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  };
  Player.prototype.pause = function () { this.playing = false; this.render(); };
  Player.prototype.resize = function () { this.maps.forEach(function (m) { m.resize(); }); this.render(); };

  var players = Array.prototype.map.call(document.querySelectorAll(".nm-set"), function (set) { return new Player(set); });
  // Frame mode, for rendering video and stills (site/render_wide.py): draw one fixed moment and do nothing else.
  if (window.NM_FRAME) {
    players.forEach(function (p) {
      if (window.NM_FRAME.sec) { p.perRound = window.NM_FRAME.sec; }
      if (window.NM_FRAME.upto !== undefined) { p.last = Math.min(p.last, window.NM_FRAME.upto); }
      p.time = window.NM_FRAME.round !== undefined ? START_HOLD + window.NM_FRAME.round * p.perRound : window.NM_FRAME.time;
      p.clock = p.time;
      if (p.reader) { p.reader.load(); }
      p.render();
    });
    return;
  }
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var p = players.filter(function (pl) { return pl.grid === e.target; })[0];
        p.visible = e.isIntersecting;
        if (p.visible && p.reader) { p.reader.load(); }
        if (p.visible && !p.userPaused) { p.play(); } else if (!p.visible) { p.pause(); }
      });
    }, {threshold: 0.35});
    players.forEach(function (p) { io.observe(p.grid); });
  } else {
    players.forEach(function (p) { if (p.reader) { p.reader.load(); } if (!REDUCED) { p.play(); } });
  }
  var pending = null;
  window.addEventListener("resize", function () {
    clearTimeout(pending);
    pending = setTimeout(function () { players.forEach(function (p) { p.resize(); }); }, 120);
  });
})();
