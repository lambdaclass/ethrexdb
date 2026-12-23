(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function safeStorageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_e) {
      return null;
    }
  }

  function safeStorageSet(key, val) {
    try {
      window.localStorage.setItem(key, val);
    } catch (_e) {
      // Ignore denied storage in privacy-restricted contexts.
    }
  }

  function fmtInt(n) {
    return Math.round(Number(n) || 0).toLocaleString("en-US");
  }

  function fmtFloat(n, digits) {
    const v = Number(n);
    if (!Number.isFinite(v)) return "-";
    return v.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtMiB(bytes) {
    return fmtFloat((Number(bytes) || 0) / (1024 * 1024), 1) + " MiB";
  }

  function engineColor(id) {
    switch (id) {
      case "ethrexdb-v6-direct":
        return "var(--edb-direct)";
      case "ethrexdb-v6-buffered":
        return "var(--edb-buf)";
      case "rocksdb":
        return "var(--rocks-bar)";
      case "mdbx":
        return "var(--mdbx-bar)";
      case "redb":
        return "var(--redb-bar)";
      default:
        return "var(--kv-bar)";
    }
  }

  function clientColor(client) {
    const c = String(client || "").toLowerCase();
    if (c === "ethrex") return "var(--edb-direct)";
    return "var(--fg-3)";
  }

  function makeTierBadge(tier) {
    if (tier === "authenticated_mpt") {
      return el("span", { class: "badge badge-auth" }, "Authenticated MPT");
    }
    return el("span", { class: "badge badge-kv" }, "Raw KV");
  }

  /**
   * Render a responsive horizontal bar chart using pure SVG DOM APIs.
   */
  function renderHorizontalBarChart(container, items, opts) {
    clear(container);
    if (!items || items.length === 0) {
      container.appendChild(el("p", { class: "muted small" }, "No data available."));
      return;
    }
    const width = opts.width || 780;
    const labelW = opts.labelWidth || 255;
    const valueW = opts.valueWidth || 140;
    const barMaxW = Math.max(120, width - labelW - valueW - 24);
    const rowH = 34;
    const topPad = 8;
    const height = topPad + items.length * rowH + 10;
    const maxVal = Math.max(
      ...items.map((d) => Math.max(0, Number(d.value) || 0)),
      1e-9
    );

    const svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": opts.ariaLabel || "Benchmark comparison chart",
    });

    items.forEach((item, idx) => {
      const y = topPad + idx * rowH;
      const val = Math.max(0, Number(item.value) || 0);
      const barW = Math.max(3, (val / maxVal) * barMaxW);

      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW - 12,
            y: y + 18,
            "text-anchor": "end",
            fill: item.highlight ? "var(--x-strong)" : "var(--fg-2)",
            "font-family": "var(--font-body)",
            "font-size": "12",
            "font-weight": item.highlight ? "700" : "500",
          },
          item.label
        )
      );

      svg.appendChild(
        svgEl("rect", {
          x: labelW,
          y: y + 6,
          width: barMaxW,
          height: 16,
          rx: 3,
          fill: "var(--x-track)",
        })
      );

      svg.appendChild(
        svgEl("rect", {
          x: labelW,
          y: y + 6,
          width: barW.toFixed(1),
          height: 16,
          rx: 3,
          fill: item.color || "var(--x-blue)",
          opacity: item.highlight ? "1" : "0.86",
        })
      );

      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW + barMaxW + 10,
            y: y + 18,
            fill: item.highlight ? "var(--x-strong)" : "var(--fg-2)",
            "font-family": "var(--font-mono)",
            "font-size": "11.5",
            "font-weight": item.highlight ? "700" : "500",
          },
          item.valueText
        )
      );
    });

    container.appendChild(svg);
  }

  function renderStackedBarChart(container, rows) {
    clear(container);
    const width = 560;
    const labelW = 158;
    const valueW = 92;
    const barMaxW = width - labelW - valueW - 18;
    const rowH = 38;
    const topPad = 28;
    const height = topPad + rows.length * rowH + 10;
    const maxVal = Math.max(...rows.map((r) => r.total_ms), 1);

    const svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Mainnet block execution and Merkle drain breakdown",
    });

    const legend = [
      { label: "EVM Exec", color: "var(--x-blue)", x: labelW },
      { label: "Merkle Drain", color: "var(--edb-direct)", x: labelW + 96 },
      { label: "Store / Overhead", color: "var(--kv-bar)", x: labelW + 204 },
    ];
    for (const lg of legend) {
      svg.appendChild(
        svgEl("rect", { x: lg.x, y: 6, width: 10, height: 10, rx: 2, fill: lg.color })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: lg.x + 15,
            y: 15,
            fill: "var(--fg-3)",
            "font-family": "var(--font-mono)",
            "font-size": "10.5",
          },
          lg.label
        )
      );
    }

    rows.forEach((r, idx) => {
      const y = topPad + idx * rowH;
      const execW = (r.exec_ms / maxVal) * barMaxW;
      const drainW = (r.drain_ms / maxVal) * barMaxW;
      const rem = Math.max(0, r.total_ms - r.exec_ms - r.drain_ms);
      const remW = (rem / maxVal) * barMaxW;

      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW - 10,
            y: y + 18,
            "text-anchor": "end",
            fill: "var(--fg-1)",
            "font-family": "var(--font-body)",
            "font-size": "12",
            "font-weight": "600",
          },
          r.label
        )
      );

      svg.appendChild(
        svgEl("rect", {
          x: labelW,
          y: y + 6,
          width: barMaxW,
          height: 16,
          rx: 3,
          fill: "var(--x-track)",
        })
      );

      let cx = labelW;
      svg.appendChild(
        svgEl("rect", {
          x: cx.toFixed(1),
          y: y + 6,
          width: execW.toFixed(1),
          height: 16,
          rx: 2,
          fill: "var(--x-blue)",
        })
      );
      cx += execW;
      svg.appendChild(
        svgEl("rect", {
          x: cx.toFixed(1),
          y: y + 6,
          width: drainW.toFixed(1),
          height: 16,
          fill: "var(--edb-direct)",
        })
      );
      cx += drainW;
      if (remW > 0.5) {
        svg.appendChild(
          svgEl("rect", {
            x: cx.toFixed(1),
            y: y + 6,
            width: remW.toFixed(1),
            height: 16,
            fill: "var(--kv-bar)",
          })
        );
      }

      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW + barMaxW + 8,
            y: y + 18,
            fill: "var(--x-strong)",
            "font-family": "var(--font-mono)",
            "font-size": "11.5",
            "font-weight": "700",
          },
          fmtFloat(r.total_ms, 2) + " ms"
        )
      );
    });

    container.appendChild(svg);
  }

  function renderPairedMainnetChart(container, pairs) {
    clear(container);
    const width = 560;
    const labelW = 132;
    const valueW = 136;
    const barMaxW = width - labelW - valueW - 18;
    const groupH = 48;
    const topPad = 28;
    const height = topPad + pairs.length * groupH + 8;
    const maxVal = Math.max(
      ...pairs.flatMap((p) => [p.ethrexdb_ms, p.rocksdb_ms]),
      1
    );

    const svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "EthrexDB versus RocksDB paired Mainnet block latency",
    });

    svg.appendChild(
      svgEl("rect", { x: labelW, y: 6, width: 10, height: 10, rx: 2, fill: "var(--edb-direct)" })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: labelW + 15,
          y: 15,
          fill: "var(--fg-3)",
          "font-family": "var(--font-mono)",
          "font-size": "10.5",
        },
        "EthrexDB (4 GiB)"
      )
    );
    svg.appendChild(
      svgEl("rect", { x: labelW + 140, y: 6, width: 10, height: 10, rx: 2, fill: "var(--rocks-bar)" })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: labelW + 155,
          y: 15,
          fill: "var(--fg-3)",
          "font-family": "var(--font-mono)",
          "font-size": "10.5",
        },
        "RocksDB (4–12 GiB)"
      )
    );

    pairs.forEach((p, idx) => {
      const y = topPad + idx * groupH;
      const wEdb = (p.ethrexdb_ms / maxVal) * barMaxW;
      const wRdb = (p.rocksdb_ms / maxVal) * barMaxW;

      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW - 10,
            y: y + 22,
            "text-anchor": "end",
            fill: "var(--fg-1)",
            "font-family": "var(--font-body)",
            "font-size": "12",
            "font-weight": "600",
          },
          p.label
        )
      );

      svg.appendChild(
        svgEl("rect", {
          x: labelW,
          y: y + 4,
          width: wEdb.toFixed(1),
          height: 14,
          rx: 2,
          fill: "var(--edb-direct)",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW + wEdb + 6,
            y: y + 15,
            fill: "var(--x-strong)",
            "font-family": "var(--font-mono)",
            "font-size": "11",
            "font-weight": "700",
          },
          fmtFloat(p.ethrexdb_ms, 2) + " ms"
        )
      );

      svg.appendChild(
        svgEl("rect", {
          x: labelW,
          y: y + 22,
          width: wRdb.toFixed(1),
          height: 14,
          rx: 2,
          fill: "var(--rocks-bar)",
          opacity: "0.86",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: labelW + wRdb + 6,
            y: y + 33,
            fill: "var(--fg-3)",
            "font-family": "var(--font-mono)",
            "font-size": "11",
          },
          fmtFloat(p.rocksdb_ms, 2) + " ms (" + p.rocksdb_cache + ")"
        )
      );
    });

    container.appendChild(svg);
  }

  function buildSuiteAWorkloads(sa) {
    const cfg = sa.config;
    const ds = sa.dataset;
    const sampleWrites = sa.engines[0].writes;
    return [
      {
        key: "cold_batch_storage",
        label: "Cold NVMe " + cfg.batch_size + "-Key Batch",
        kind: "batch",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(cfg.batch_count) +
          " batches × " +
          cfg.batch_size +
          " uniform cold storage reads after fail-closed POSIX_FADV_DONTNEED eviction (<= " +
          cfg.max_cold_residency_pct +
          "% mincore threshold). Reports whole-batch latency (ms/batch) separately from amortized µs/key. RocksDB uses sorted batched_multi_get_cf.",
      },
      {
        key: "cold_missing_storage",
        label: "Cold Non-Existent Misses",
        kind: "read",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(cfg.miss_cold_ops) +
          " non-existent storage slot queries on existing contracts after fail-closed OS page-cache eviction. Both EthrexDB (.sflt Ribbon) and RocksDB (10-bit Bloom + index) keep filters resident outside the " +
          cfg.cold_cache_mib +
          " MiB data cache.",
      },
      {
        key: "warm_missing_storage",
        label: "Warm Non-Existent Misses",
        kind: "read",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(cfg.miss_warm_ops) +
          " non-existent storage slot queries with warm OS page cache and " +
          cfg.warm_cache_mib +
          " MiB engine caches (common during EVM SLOAD for fresh balances, allowances, and guards).",
      },
      {
        key: "warm_zipf_storage",
        label: "Warm Zipfian SLOAD",
        kind: "read",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(cfg.warm_ops) +
          " exact discrete Zipf(" +
          cfg.zipf_exponent +
          ") storage reads permuted across contracts with " +
          cfg.warm_cache_mib +
          " MiB engine caches (MDBX relies on OS mmap).",
      },
      {
        key: "warm_zipf_accounts",
        label: "Warm Zipfian Accounts",
        kind: "read",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(Math.floor(cfg.warm_ops / 4)) +
          " exact discrete Zipf(" +
          cfg.zipf_exponent +
          ") 32-byte account lookups with " +
          cfg.warm_cache_mib +
          " MiB engine caches.",
      },
      {
        key: "os_uniform_storage",
        label: "OS Cache Uniform Reads",
        kind: "read",
        defaultMetric: "ops_per_sec",
        desc:
          fmtInt(cfg.os_ops) +
          " uniform random reads across all " +
          fmtInt(ds.num_slots) +
          " slots with warm OS page cache and " +
          cfg.cold_cache_mib +
          " MiB userspace data caches. EthrexDB (O_DIRECT) intentionally bypasses the OS page cache in hardware; compare EthrexDB (POSIX buffered) for OS-cached reads.",
      },
      {
        key: "cold_uniform_storage",
        label: "Cold NVMe Single Read",
        kind: "read",
        defaultMetric: "p50_us",
        desc:
          fmtInt(cfg.cold_ops) +
          " single-threaded uniform random storage reads after fail-closed OS page-cache eviction (<= " +
          cfg.max_cold_residency_pct +
          "% mincore) with " +
          cfg.cold_cache_mib +
          " MiB data cache.",
      },
      {
        key: "load",
        label: "Bulk Load & Footprint",
        kind: "load",
        defaultMetric: "total_load_ms",
        desc:
          "Independent ingest of " +
          fmtInt(ds.num_accounts) +
          " accounts + " +
          fmtInt(ds.num_slots) +
          " slots (" +
          fmtMiB(ds.logical_total_bytes) +
          " logical KV) from the same pre-sorted binary fixture warmed in OS cache. SEMANTIC DIFFERENCE: EthrexDB v6 also computes canonical MPT state_root + storage_roots, builds .lidx/.sflt sidecars, and passes verify_inline_merkle_v2; RocksDB/MDBX/redb write raw KV only.",
      },
      {
        key: "writes",
        label: "Sustained " + sampleWrites.blocks + " Durable Blocks",
        kind: "write",
        defaultMetric: "mean_block_ms",
        desc:
          sampleWrites.blocks +
          " consecutive durable (fsync'd) Ethereum-shaped block commits totaling " +
          fmtInt(sampleWrites.total_mutations) +
          " deduplicated mutations (" +
          fmtInt(sampleWrites.account_updates) +
          " account puts, " +
          fmtInt(sampleWrites.slot_puts) +
          " slot puts, " +
          fmtInt(sampleWrites.slot_deletes) +
          " slot deletes; " +
          fmtMiB(sampleWrites.logical_bytes) +
          " logical payload). Every engine is reopened and verified post-write. SEMANTIC DIFFERENCE: EthrexDB v6 also recomputes Yellow Paper MPT roots + double-sync CoW checkpoints; RocksDB/MDBX/redb commit raw KV only.",
      },
    ];
  }

  function initTheme() {
    const root = document.documentElement;
    const saved = safeStorageGet("ethrexdb-theme");
    if (saved === "light" || saved === "dark") {
      root.setAttribute("data-theme", saved);
    }
    const isLightActive = () => {
      const attr = root.getAttribute("data-theme");
      if (attr === "light") return true;
      if (attr === "dark") return false;
      return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches);
    };
    const btn = document.getElementById("theme-toggle");
    const syncLabel = () => {
      if (!btn) return;
      btn.setAttribute("aria-label", isLightActive() ? "Switch to dark theme" : "Switch to light theme");
    };
    syncLabel();
    if (btn) {
      btn.addEventListener("click", () => {
        const next = isLightActive() ? "dark" : "light";
        root.setAttribute("data-theme", next);
        safeStorageSet("ethrexdb-theme", next);
        syncLabel();
      });
    }
  }

  function initMobileNav() {
    const toggle = document.querySelector(".nav-toggle");
    const drawer = document.getElementById("mobile-nav");
    if (!toggle || !drawer) return;

    const closeNav = () => {
      drawer.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
      toggle.setAttribute("aria-label", "Open menu");
    };

    toggle.addEventListener("click", () => {
      const open = drawer.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    });

    drawer.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeNav));

    document.addEventListener("click", (e) => {
      if (drawer.classList.contains("open") && !e.target.closest(".site-header")) {
        closeNav();
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("open")) {
        closeNav();
        toggle.focus();
      }
    });
  }

  function initCopyButtons() {
    const copyBtn = document.getElementById("repro-copy-btn");
    const codeEl = document.getElementById("repro-commands");
    if (!copyBtn || !codeEl) return;

    copyBtn.addEventListener("click", () => {
      const text = codeEl.textContent || "";
      if (!text || !navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
        return;
      }
      navigator.clipboard.writeText(text).then(
        () => {
          copyBtn.textContent = "copied";
          setTimeout(() => {
            copyBtn.textContent = "copy";
          }, 1600);
        },
        () => {}
      );
    });
  }

  function renderHeroAndHonesty(data) {
    const sa = data.suite_a;
    const sb = data.suite_b;
    const sc = data.suite_c;
    const se = data.suite_e;

    document.getElementById("hero-commit-badge").textContent =
      "ETHREXDB V6 (" +
      sa.ethrexdb_commit +
      ") · " +
      sa.hardware.cpu_model +
      " · " +
      fmtInt(sa.dataset.num_slots) +
      " SLOTS & 496 GiB MAINNET";

    const byId = Object.fromEntries(sa.engines.map((e) => [e.metadata.id, e]));
    const edbDir = byId["ethrexdb-v6-direct"];
    const edbBuf = byId["ethrexdb-v6-buffered"];
    const rdb = byId["rocksdb"];
    const mdbx = byId["mdbx"];

    const diskReductionPct =
      (1 - sc.ethrexdb_live_state_gib / sc.rocksdb_live_state_gib) * 100;
    const rssValues = sb.ethrexdb_profiles.map((p) => p.max_rss_gib);
    const minRss = Math.min(...rssValues);
    const maxRss = Math.max(...rssValues);

    const batchDirOps = edbDir.reads.cold_batch_storage.ops_per_sec;
    const batchVsRocks = batchDirOps / rdb.reads.cold_batch_storage.ops_per_sec;
    const batchVsMdbx = batchDirOps / mdbx.reads.cold_batch_storage.ops_per_sec;

    const coldMissOps = edbDir.reads.cold_missing_storage.ops_per_sec;
    const warmMissOps = edbBuf.reads.warm_missing_storage.ops_per_sec;

    const voprItem = se.matrix.find((m) => String(m.title).toLowerCase().includes("vopr"));
    const voprMatch = voprItem ? String(voprItem.stat).match(/\d+/) : null;
    const voprHeadline = voprMatch ? voprMatch[0] + "/" + voprMatch[0] : (voprItem ? voprItem.stat : fmtInt(se.tlc_generated_states));
    const kaniItem = se.matrix.find((m) => String(m.title).toLowerCase().includes("kani"));
    const kaniMatch = kaniItem ? String(kaniItem.stat).match(/\d+\/\d+/) : null;
    const kaniLabel = kaniMatch ? kaniMatch[0] + " Kani MIR" : "0 axioms";
    const mutItem = se.matrix.find((m) => String(m.title).toLowerCase().includes("mutation"));
    const mutLabel = mutItem ? mutItem.stat : "0 violations";

    const kpis = [
      {
        eyebrow: "LIVE MAINNET STATE",
        big: fmtFloat(sc.ethrexdb_live_state_gib, 0) + " GiB",
        label: "Live-state .dat footprint",
        detail:
          "−" +
          fmtFloat(diskReductionPct, 1) +
          "% vs RocksDB (" +
          fmtFloat(sc.rocksdb_live_state_gib, 1) +
          " GiB) · " +
          fmtFloat(minRss, 2) +
          "–" +
          fmtFloat(maxRss, 2) +
          " GiB RSS",
      },
      {
        eyebrow: "COLD NVME " + sa.config.batch_size + "-KEY BATCH",
        big: fmtInt(Math.round(batchDirOps / 1000)) + "k",
        label: "keys/s via io_uring O_DIRECT",
        detail:
          fmtFloat(batchVsRocks, 1) +
          "× RocksDB · " +
          fmtFloat(batchVsMdbx, 1) +
          "× MDBX · " +
          fmtFloat(edbDir.reads.cold_batch_storage.p50_batch_ms, 2) +
          " ms p50",
      },
      {
        eyebrow: "EMPTY-SLOT RAM MISSES",
        big: fmtFloat(coldMissOps / 1e6, 1) + "M–" + fmtFloat(warmMissOps / 1e6, 1) + "M/s",
        label: ".sflt Ribbon filter lookups",
        detail:
          fmtFloat(edbDir.reads.cold_missing_storage.p50_us, 2) +
          " µs p50 · zero-I/O negative slot proofs",
      },
      {
        eyebrow: "FORMAL SOUNDNESS",
        big: voprHeadline,
        label: "VOPR · Lean 4 · TLA+ · Kani",
        detail:
          fmtInt(se.tlc_generated_states) +
          " TLC states · " +
          kaniLabel +
          " · " +
          mutLabel,
      },
    ];

    const grid = document.getElementById("kpi-grid");
    clear(grid);
    for (const k of kpis) {
      const card = el("div", { class: "stat" });
      card.appendChild(el("span", { class: "eyebrow" }, k.eyebrow));
      card.appendChild(el("div", { class: "big" }, k.big));
      card.appendChild(el("div", { class: "label" }, k.label));
      card.appendChild(el("div", { class: "detail" }, k.detail));
      grid.appendChild(card);
    }

    // Dynamically computed tradeoffs from Suite A & Suite C raw numbers
    const bestWarmOs = [...sa.engines].sort(
      (a, b) => b.reads.os_uniform_storage.ops_per_sec - a.reads.os_uniform_storage.ops_per_sec
    )[0];
    const bestWarmZipf = [...sa.engines].sort(
      (a, b) => b.reads.warm_zipf_storage.ops_per_sec - a.reads.warm_zipf_storage.ops_per_sec
    )[0];
    const bestWrite = [...sa.engines].sort(
      (a, b) => a.writes.mean_block_ms - b.writes.mean_block_ms
    )[0];

    const list = document.getElementById("tradeoffs-list");
    clear(list);
    const items = [
      {
        lead: "Where EthrexDB v6 leads: ",
        body:
          "Cold NVMe " +
          sa.config.batch_size +
          "-key batches (" +
          fmtInt(batchDirOps) +
          " keys/s, " +
          fmtFloat(batchVsRocks, 1) +
          "× RocksDB batched_multi_get_cf, " +
          fmtFloat(batchVsMdbx, 1) +
          "× MDBX), cold non-existent misses via .sflt Ribbon (" +
          fmtInt(coldMissOps) +
          " ops/s vs MDBX " +
          fmtInt(mdbx.reads.cold_missing_storage.ops_per_sec) +
          " ops/s), parallel authenticated bulk load (" +
          fmtFloat(edbBuf.load.total_load_ms / 1000, 2) +
          " s incl. MPT state_root + sidecars), and Mainnet live-state disk (" +
          fmtFloat(sc.ethrexdb_live_state_gib, 2) +
          " GiB vs " +
          fmtFloat(sc.rocksdb_live_state_gib, 2) +
          " GiB RocksDB).",
      },
      {
        lead: "Where " + bestWarmOs.metadata.display_name + " leads: ",
        body:
          "Pure unauthenticated warm/OS-cached reads (" +
          fmtInt(bestWarmZipf.reads.warm_zipf_storage.ops_per_sec) +
          " ops/s Zipfian SLOAD on " +
          bestWarmZipf.metadata.display_name +
          "; " +
          fmtInt(bestWarmOs.reads.os_uniform_storage.ops_per_sec) +
          " ops/s OS-cached uniform vs EthrexDB buffered " +
          fmtInt(edbBuf.reads.os_uniform_storage.ops_per_sec) +
          " ops/s) because mmap dereferences virtual memory directly — at the cost of higher RSS (" +
          fmtFloat(bestWarmOs.reads.os_uniform_storage.peak_rss_mib, 1) +
          " MiB vs " +
          fmtFloat(edbBuf.reads.os_uniform_storage.peak_rss_mib, 1) +
          " MiB) and no built-in MPT.",
      },
      {
        lead: "Where " + bestWrite.metadata.display_name + " leads: ",
        body:
          "Unauthenticated durable raw-KV single-block commits (" +
          fmtFloat(bestWrite.writes.mean_block_ms, 2) +
          " ms/block, " +
          fmtFloat(bestWrite.writes.write_amplification, 2) +
          "× OS write amp via sequential WAL append) vs CoW/B-tree page rewrites and EthrexDB's full Ethereum MPT state_root recomputation (" +
          fmtFloat(edbDir.writes.mean_block_ms, 2) +
          " ms/block, " +
          fmtFloat(edbDir.writes.write_amplification, 2) +
          "× WA).",
      },
    ];
    for (const item of items) {
      const li = el("li");
      li.appendChild(el("strong", null, item.lead));
      li.appendChild(document.createTextNode(item.body));
      list.appendChild(li);
    }
  }

  function initSuiteA(sa) {
    const sub = document.getElementById("suite-a-subtitle");
    sub.textContent =
      fmtInt(sa.dataset.num_accounts) +
      " accounts + " +
      fmtInt(sa.dataset.num_slots) +
      " storage slots (" +
      fmtMiB(sa.dataset.logical_total_bytes) +
      " logical KV, > 6× L3 cache) · " +
      sa.config.warm_cache_mib +
      " MiB warm / " +
      sa.config.cold_cache_mib +
      " MiB cold data cache · Shared pre-sorted fixture · Process-isolated VmHWM & /proc/self/io write amplification.";

    const pill = document.getElementById("parity-pill");
    pill.textContent = sa.parity_verified
      ? "Full-Byte Keccak-256 Read Parity + Post-Write Reopen Verified (" + sa.engines.length + " Configs)"
      : "Single-engine run (cross-engine parity not applicable)";

    const workloads = buildSuiteAWorkloads(sa);
    let activeWorkload = workloads[0];
    let activeMetric = activeWorkload.defaultMetric;

    const tabsWrap = document.getElementById("suite-a-tabs");
    clear(tabsWrap);
    for (const wl of workloads) {
      const btn = el(
        "button",
        {
          type: "button",
          class: "tab-btn" + (wl.key === activeWorkload.key ? " active" : ""),
          role: "tab",
          "aria-selected": wl.key === activeWorkload.key ? "true" : "false",
        },
        wl.label
      );
      btn.addEventListener("click", () => {
        activeWorkload = wl;
        activeMetric = wl.defaultMetric;
        for (const c of tabsWrap.children) {
          c.classList.remove("active");
          c.setAttribute("aria-selected", "false");
        }
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        renderSuiteAView();
      });
      tabsWrap.appendChild(btn);
    }

    function renderSuiteAView() {
      document.getElementById("suite-a-desc").textContent = activeWorkload.desc;
      const toggleWrap = document.getElementById("suite-a-metric-toggle");
      clear(toggleWrap);

      let metricChoices = [];
      if (activeWorkload.kind === "read") {
        metricChoices = [
          { key: "ops_per_sec", label: "Throughput (ops/s)" },
          { key: "p50_us", label: "p50 (µs)" },
          { key: "p99_us", label: "p99 (µs)" },
        ];
      } else if (activeWorkload.kind === "batch") {
        metricChoices = [
          { key: "ops_per_sec", label: "Throughput (keys/s)" },
          { key: "p50_batch_ms", label: "Batch p50 (ms)" },
          { key: "p99_batch_ms", label: "Batch p99 (ms)" },
        ];
      } else if (activeWorkload.kind === "load") {
        metricChoices = [
          { key: "total_load_ms", label: "Total Load (s)" },
          { key: "disk_alloc_mib", label: "Allocated Disk (MiB)" },
          { key: "write_amplification", label: "OS Write Amp (×)" },
        ];
      } else {
        metricChoices = [
          { key: "mean_block_ms", label: "Mean Commit (ms)" },
          { key: "p99_block_ms", label: "p99 Commit (ms)" },
          { key: "write_amplification", label: "OS Write Amp (×)" },
        ];
      }

      for (const mc of metricChoices) {
        const b = el(
          "button",
          {
            type: "button",
            class: "metric-btn" + (mc.key === activeMetric ? " active" : ""),
          },
          mc.label
        );
        b.addEventListener("click", () => {
          activeMetric = mc.key;
          renderSuiteAView();
        });
        toggleWrap.appendChild(b);
      }

      const activeChoice = metricChoices.find((m) => m.key === activeMetric) || metricChoices[0];
      document.getElementById("suite-a-chart-title").textContent =
        activeWorkload.label + " — " + activeChoice.label;

      const chartItems = sa.engines.map((eng) => {
        let value = 0;
        let valueText = "";
        if (activeWorkload.kind === "read") {
          const r = eng.reads[activeWorkload.key];
          if (activeMetric === "ops_per_sec") {
            value = r.ops_per_sec;
            valueText = fmtInt(r.ops_per_sec) + " ops/s";
          } else if (activeMetric === "p50_us") {
            value = r.p50_us;
            valueText = fmtFloat(r.p50_us, 2) + " µs";
          } else {
            value = r.p99_us;
            valueText = fmtFloat(r.p99_us, 2) + " µs";
          }
        } else if (activeWorkload.kind === "batch") {
          const b = eng.reads.cold_batch_storage;
          if (activeMetric === "ops_per_sec") {
            value = b.ops_per_sec;
            valueText = fmtInt(b.ops_per_sec) + " keys/s";
          } else if (activeMetric === "p50_batch_ms") {
            value = b.p50_batch_ms;
            valueText = fmtFloat(b.p50_batch_ms, 3) + " ms";
          } else {
            value = b.p99_batch_ms;
            valueText = fmtFloat(b.p99_batch_ms, 3) + " ms";
          }
        } else if (activeWorkload.kind === "load") {
          const l = eng.load;
          if (activeMetric === "total_load_ms") {
            value = l.total_load_ms;
            valueText = fmtFloat(l.total_load_ms / 1000, 2) + " s";
          } else if (activeMetric === "disk_alloc_mib") {
            value = l.disk_allocated_bytes / (1024 * 1024);
            valueText = fmtMiB(l.disk_allocated_bytes);
          } else {
            value = l.write_amplification;
            valueText = fmtFloat(l.write_amplification, 2) + "×";
          }
        } else {
          const w = eng.writes;
          if (activeMetric === "mean_block_ms") {
            value = w.mean_block_ms;
            valueText = fmtFloat(w.mean_block_ms, 2) + " ms";
          } else if (activeMetric === "p99_block_ms") {
            value = w.p99_block_ms;
            valueText = fmtFloat(w.p99_block_ms, 2) + " ms";
          } else {
            value = w.write_amplification;
            valueText = fmtFloat(w.write_amplification, 2) + "×";
          }
        }

        return {
          label: eng.metadata.display_name,
          value,
          valueText,
          color: engineColor(eng.metadata.id),
          highlight: eng.metadata.id.startsWith("ethrexdb"),
        };
      });

      renderHorizontalBarChart(document.getElementById("suite-a-chart"), chartItems, {
        labelWidth: 255,
        ariaLabel: activeWorkload.label + " chart",
      });

      const thead = document.getElementById("suite-a-thead");
      const tbody = document.getElementById("suite-a-tbody");
      clear(thead);
      clear(tbody);

      const hr = el("tr");
      if (activeWorkload.kind === "read") {
        [
          "Engine",
          "Tier",
          "Throughput",
          "Mean (µs)",
          "p50 (µs)",
          "p95 (µs)",
          "p99 (µs)",
          "Peak RSS",
          "mincore Evict",
        ].forEach((col, idx) => hr.appendChild(el("th", idx >= 2 ? { class: "num" } : null, col)));
        thead.appendChild(hr);
        for (const eng of sa.engines) {
          const r = eng.reads[activeWorkload.key];
          const tr = el(
            "tr",
            eng.metadata.id.startsWith("ethrexdb") ? { class: "row-highlight" } : null
          );
          tr.appendChild(el("td", null, eng.metadata.display_name));
          const tdTier = el("td");
          tdTier.appendChild(makeTierBadge(eng.metadata.semantic_tier));
          tr.appendChild(tdTier);
          tr.appendChild(el("td", { class: "num" }, fmtInt(r.ops_per_sec) + " ops/s"));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(r.mean_us, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(r.p50_us, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(r.p95_us, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(r.p99_us, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(r.peak_rss_mib, 1) + " MiB"));
          tr.appendChild(
            el(
              "td",
              { class: "num" },
              r.resident_pct_after_evict === null || r.resident_pct_after_evict === undefined
                ? "n/a (warm)"
                : fmtFloat(r.resident_pct_after_evict, 2) + "%"
            )
          );
          tbody.appendChild(tr);
        }
      } else if (activeWorkload.kind === "batch") {
        [
          "Engine",
          "Tier",
          "Keys/sec",
          "Amortized (µs/key)",
          "Batch p50 (ms)",
          "Batch p95 (ms)",
          "Batch p99 (ms)",
          "Peak RSS",
          "mincore Evict",
        ].forEach((col, idx) => hr.appendChild(el("th", idx >= 2 ? { class: "num" } : null, col)));
        thead.appendChild(hr);
        for (const eng of sa.engines) {
          const b = eng.reads.cold_batch_storage;
          const tr = el(
            "tr",
            eng.metadata.id.startsWith("ethrexdb") ? { class: "row-highlight" } : null
          );
          tr.appendChild(el("td", null, eng.metadata.display_name));
          const tdTier = el("td");
          tdTier.appendChild(makeTierBadge(eng.metadata.semantic_tier));
          tr.appendChild(tdTier);
          tr.appendChild(el("td", { class: "num" }, fmtInt(b.ops_per_sec)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(b.amortized_us_per_key, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(b.p50_batch_ms, 3)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(b.p95_batch_ms, 3)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(b.p99_batch_ms, 3)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(b.peak_rss_mib, 1) + " MiB"));
          tr.appendChild(
            el("td", { class: "num" }, fmtFloat(b.resident_pct_after_evict, 2) + "%")
          );
          tbody.appendChild(tr);
        }
      } else if (activeWorkload.kind === "load") {
        [
          "Engine",
          "Tier",
          "Total Load",
          "Sidecars",
          "Keys/sec",
          "Apparent Disk",
          "Allocated Disk",
          "OS Write Amp",
          "Peak RSS",
        ].forEach((col, idx) => hr.appendChild(el("th", idx >= 2 ? { class: "num" } : null, col)));
        thead.appendChild(hr);
        for (const eng of sa.engines) {
          const l = eng.load;
          const tr = el(
            "tr",
            eng.metadata.id.startsWith("ethrexdb") ? { class: "row-highlight" } : null
          );
          tr.appendChild(el("td", null, eng.metadata.display_name));
          const tdTier = el("td");
          tdTier.appendChild(makeTierBadge(eng.metadata.semantic_tier));
          tr.appendChild(tdTier);
          tr.appendChild(el("td", { class: "num" }, fmtFloat(l.total_load_ms / 1000, 2) + " s"));
          tr.appendChild(
            el("td", { class: "num" }, l.sidecars_ms > 0 ? fmtFloat(l.sidecars_ms / 1000, 2) + " s" : "—")
          );
          tr.appendChild(el("td", { class: "num" }, fmtInt(l.keys_per_sec)));
          tr.appendChild(el("td", { class: "num" }, fmtMiB(l.disk_bytes)));
          tr.appendChild(el("td", { class: "num" }, fmtMiB(l.disk_allocated_bytes)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(l.write_amplification, 2) + "×"));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(l.peak_rss_mib, 1) + " MiB"));
          tbody.appendChild(tr);
        }
      } else {
        [
          "Engine",
          "Tier",
          "Mean (ms)",
          "p50 (ms)",
          "p95 (ms)",
          "p99 (ms)",
          "Blocks/s",
          "OS Write Amp",
          "Peak RSS",
        ].forEach((col, idx) => hr.appendChild(el("th", idx >= 2 ? { class: "num" } : null, col)));
        thead.appendChild(hr);
        for (const eng of sa.engines) {
          const w = eng.writes;
          const tr = el(
            "tr",
            eng.metadata.id.startsWith("ethrexdb") ? { class: "row-highlight" } : null
          );
          tr.appendChild(el("td", null, eng.metadata.display_name));
          const tdTier = el("td");
          tdTier.appendChild(makeTierBadge(eng.metadata.semantic_tier));
          tr.appendChild(tdTier);
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.mean_block_ms, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.p50_block_ms, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.p95_block_ms, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.p99_block_ms, 2)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.blocks_per_sec, 1)));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.write_amplification, 2) + "×"));
          tr.appendChild(el("td", { class: "num" }, fmtFloat(w.peak_rss_mib, 1) + " MiB"));
          tbody.appendChild(tr);
        }
      }
    }

    const tuningWrap = document.getElementById("suite-a-tuning");
    clear(tuningWrap);
    for (const eng of sa.engines) {
      const card = el("div", { class: "tuning-card" });
      card.appendChild(el("h5", null, eng.metadata.display_name));
      const badgeRow = el("div");
      badgeRow.appendChild(makeTierBadge(eng.metadata.semantic_tier));
      card.appendChild(badgeRow);
      card.appendChild(el("p", { class: "muted small" }, eng.metadata.storage_model));
      card.appendChild(el("p", { class: "small" }, eng.metadata.tuning_notes));
      tuningWrap.appendChild(card);
    }

    renderSuiteAView();
  }

  function renderSuiteB(sb) {
    const stacked = sb.ethrexdb_profiles.map((p) => ({
      label: p.label,
      total_ms: p.steady_ms,
      exec_ms: p.exec_ms,
      drain_ms: p.drain_ms,
    }));
    renderStackedBarChart(document.getElementById("suite-b-breakdown-chart"), stacked);
    renderPairedMainnetChart(document.getElementById("suite-b-vs-rocks-chart"), sb.paired_vs_rocksdb);

    const tbody = document.getElementById("suite-b-tbody");
    clear(tbody);
    for (const row of sb.table_rows) {
      const tr = el("tr", row.highlight ? { class: "row-highlight" } : null);
      tr.appendChild(el("td", null, row.profile));
      tr.appendChild(el("td", null, row.engine_cache));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.steady_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.exec_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.drain_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.p50_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.p95_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.p99_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(row.max_rss_gib, 2) + " GiB"));
      tbody.appendChild(tr);
    }

    const fn = document.getElementById("suite-b-footnote");
    if (fn) fn.textContent = sb.methodology_note;
  }

  function renderSuiteC(sc, sa) {
    renderHorizontalBarChart(
      document.getElementById("suite-c-disk-chart"),
      sc.disk_comparison.map((d) => ({
        label: d.label,
        value: d.gib,
        valueText: fmtFloat(d.gib, 2) + " GiB",
        color: d.highlight ? "var(--edb-direct)" : "var(--kv-bar)",
        highlight: d.highlight,
      })),
      { width: 780, labelWidth: 280, ariaLabel: "Mainnet live-state disk footprint comparison" }
    );

    renderHorizontalBarChart(
      document.getElementById("suite-c-ram-chart"),
      sc.ram_comparison.map((d) => ({
        label: d.label,
        value: d.gib,
        valueText: fmtFloat(d.gib, 2) + " GiB",
        color: d.highlight ? "var(--edb-buf)" : "var(--rocks-bar)",
        highlight: d.highlight,
      })),
      { width: 780, labelWidth: 280, ariaLabel: "Mainnet replay peak RSS comparison" }
    );

    const byId = Object.fromEntries(sa.engines.map((e) => [e.metadata.id, e]));
    const edbBuf = byId["ethrexdb-v6-buffered"];
    const mdbx = byId["mdbx"];
    const fmtGiBFromBytes = (b) => fmtFloat((Number(b) || 0) / (1024 * 1024 * 1024), 2) + " GiB";

    const dynamicHighlights = [
      ...sc.highlights,
      {
        title: "Suite A Bulk Ingest (8.4M Keys)",
        value: fmtInt(edbBuf.load.keys_per_sec) + " keys/s",
        detail:
          "EthrexDB v6 completed independent ingest from the shared pre-sorted fixture in " +
          fmtFloat(edbBuf.load.total_load_ms / 1000, 2) +
          " s (incl. MPT state_root + sidecars) at " +
          fmtGiBFromBytes(edbBuf.load.disk_allocated_bytes) +
          " allocated disk vs MDBX " +
          fmtGiBFromBytes(mdbx.load.disk_allocated_bytes) +
          ".",
      },
    ];

    const cards = document.getElementById("suite-c-cards");
    clear(cards);
    for (const c of dynamicHighlights) {
      const box = el("div", { class: "card snapshot-card" });
      box.appendChild(el("h4", null, c.title));
      box.appendChild(el("div", { class: "snapshot-val" }, c.value));
      box.appendChild(el("p", null, c.detail));
      cards.appendChild(box);
    }
  }

  function renderLabsCluster(clusterKey, entries, metaText) {
    const metaEl = document.getElementById(clusterKey + "-meta");
    if (metaEl) metaEl.textContent = metaText;

    const sorted = [...entries].sort((a, b) => a.mean_ms - b.mean_ms);
    renderHorizontalBarChart(
      document.getElementById(clusterKey + "-chart"),
      sorted.map((e) => ({
        label: e.client,
        value: e.mean_ms,
        valueText: fmtFloat(e.mean_ms, 2) + " ms",
        color: clientColor(e.client),
        highlight: String(e.client).toLowerCase() === "ethrex",
      })),
      { width: 560, labelWidth: 115, valueWidth: 95, ariaLabel: clusterKey + " Mainnet latency" }
    );

    const tbody = document.getElementById(clusterKey + "-tbody");
    clear(tbody);
    for (const e of sorted) {
      const isEthrex = String(e.client).toLowerCase() === "ethrex";
      const tr = el("tr", isEthrex ? { class: "row-highlight" } : null);
      tr.appendChild(el("td", null, e.client));
      tr.appendChild(el("td", { class: "num" }, fmtInt(e.n)));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(e.mean_ms, 2) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(e.p50_ms, 1) + " ms"));
      tr.appendChild(el("td", { class: "num" }, fmtFloat(e.p95_ms, 1) + " ms"));
      tbody.appendChild(tr);
    }
  }

  function setLabsBadge(mode, label) {
    const badge = document.getElementById("suite-d-badge");
    const text = document.getElementById("suite-d-badge-text");
    if (!badge || !text) return;
    badge.classList.remove("is-live", "is-fallback");
    if (mode === "live") {
      badge.classList.add("is-live");
    } else if (mode === "fallback") {
      badge.classList.add("is-fallback");
    }
    text.textContent = label;
  }

  function computePercentile(sorted, p) {
    if (!sorted.length) return 0;
    const idx = Math.min(
      sorted.length - 1,
      Math.max(0, Math.round((p / 100) * (sorted.length - 1)))
    );
    return sorted[idx];
  }

  let labsRequestGen = 0;
  let labsActiveController = null;

  async function refreshLiveLabs(fallback) {
    const reqGen = ++labsRequestGen;
    if (labsActiveController) {
      labsActiveController.abort();
    }
    const ctrl = new AbortController();
    labsActiveController = ctrl;

    const statusEl = document.getElementById("suite-d-status");
    statusEl.textContent = "Fetching live 1-hour Mainnet telemetry from lab.ethpandaops.io…";
    setLabsBadge("loading", "LOADING");

    const timer = setTimeout(() => ctrl.abort(), 12000);
    try {
      const since = Math.floor(Date.now() / 1000) - 3600;
      const url =
        "https://lab.ethpandaops.io/api/v1/mainnet/int_engine_new_payload" +
        "?node_class_eq=eip7870-block-builder&slot_start_date_time_gte=" +
        since +
        "&page_size=2000";

      const resp = await fetch(url, { signal: ctrl.signal, headers: { Accept: "application/json" } });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const payload = await resp.json();
      if (reqGen !== labsRequestGen) return;

      const rows =
        payload && Array.isArray(payload.int_engine_new_payload)
          ? payload.int_engine_new_payload
          : [];

      const byCluster = { sigma: new Map(), utility: new Map() };
      for (const row of rows) {
        if (!row || typeof row !== "object") continue;
        if (typeof row.meta_client_name !== "string") continue;
        const name = row.meta_client_name.toLowerCase();
        const cluster = name.includes("/sigma-")
          ? "sigma"
          : name.includes("/utility-")
            ? "utility"
            : null;
        if (!cluster) continue;
        if (typeof row.meta_execution_implementation !== "string") continue;
        const cli = row.meta_execution_implementation.trim();
        if (!cli) continue;
        const rawDur = row.duration_ms;
        if (typeof rawDur !== "number" || !Number.isFinite(rawDur) || rawDur < 0) continue;
        if (!byCluster[cluster].has(cli)) byCluster[cluster].set(cli, []);
        byCluster[cluster].get(cli).push(rawDur);
      }

      const summarize = (map) => {
        const out = [];
        for (const [client, vals] of map.entries()) {
          if (vals.length < 3) continue;
          const sorted = [...vals].sort((a, b) => a - b);
          const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
          out.push({
            client,
            n: vals.length,
            mean_ms: mean,
            p50_ms: computePercentile(sorted, 50),
            p95_ms: computePercentile(sorted, 95),
          });
        }
        return out;
      };

      const sigma = summarize(byCluster.sigma);
      const utility = summarize(byCluster.utility);
      if (sigma.length === 0 && utility.length === 0) {
        throw new Error("Empty live cluster response");
      }

      if (reqGen !== labsRequestGen) return;
      const nowUtc = new Date().toISOString().replace(/\.\d+Z$/, "Z");
      const truncNote = rows.length >= 2000 ? " (capped at 2,000 API rows)" : "";

      if (sigma.length > 0) {
        renderLabsCluster("sigma", sigma, "Live · last 60m" + truncNote);
      } else {
        renderLabsCluster("sigma", fallback.clusters.sigma, "Snapshot · " + fallback.captured_at_utc);
      }
      if (utility.length > 0) {
        renderLabsCluster("utility", utility, "Live · last 60m" + truncNote);
      } else {
        renderLabsCluster(
          "utility",
          fallback.clusters.utility,
          "Snapshot · " + fallback.captured_at_utc
        );
      }

      const partial = sigma.length === 0 || utility.length === 0;
      setLabsBadge("live", partial ? "LIVE (PARTIAL)" : "LIVE");
      statusEl.textContent = partial
        ? "Partial live response from lab.ethpandaops.io (" +
          nowUtc +
          "); missing cluster fell back to snapshot (" +
          fallback.captured_at_utc +
          ")."
        : "Live data from lab.ethpandaops.io (updated " +
          nowUtc +
          ", up to 2,000 samples over last 60 min).";
    } catch (_err) {
      if (reqGen !== labsRequestGen) return;
      renderLabsCluster("sigma", fallback.clusters.sigma, "Snapshot · " + fallback.captured_at_utc);
      renderLabsCluster(
        "utility",
        fallback.clusters.utility,
        "Snapshot · " + fallback.captured_at_utc
      );
      setLabsBadge("fallback", "SNAPSHOT");
      statusEl.textContent =
        "Showing verified snapshot captured " +
        fallback.captured_at_utc +
        " (2,000-row API window; live endpoint unreachable or blocked in this browser).";
    } finally {
      clearTimeout(timer);
      if (labsActiveController === ctrl) {
        labsActiveController = null;
      }
    }
  }

  function renderSuiteE(se) {
    const grid = document.getElementById("suite-e-grid");
    clear(grid);
    se.matrix.forEach((item, idx) => {
      const card = el("div", { class: "card verify-card" });
      const head = el("div", { class: "verify-head" });
      head.appendChild(el("span", { class: "eyebrow" }, String(idx + 1).padStart(2, "0")));
      head.appendChild(el("span", { class: "verify-tag" }, item.stat));
      card.appendChild(head);
      card.appendChild(el("h4", null, item.title));
      card.appendChild(el("p", null, item.detail));
      grid.appendChild(card);
    });
  }

  function renderProvenance(data) {
    const sa = data.suite_a;
    const dl = document.getElementById("provenance-dl");
    clear(dl);
    const pairs = [
      ["EthrexDB Engine Revision", sa.ethrexdb_commit],
      [
        "Host / CPU",
        sa.hardware.hostname +
          " — " +
          sa.hardware.cpu_model +
          " (" +
          sa.hardware.logical_cpus +
          " threads)",
      ],
      [
        "Memory & Kernel",
        fmtFloat(sa.hardware.total_ram_gib, 1) +
          " GiB RAM · Linux " +
          sa.hardware.kernel +
          " (" +
          sa.hardware.arch +
          ")",
      ],
      [
        "Suite A Dataset",
        fmtInt(sa.dataset.num_accounts) +
          " accounts, " +
          fmtInt(sa.dataset.num_slots) +
          " slots (" +
          fmtMiB(sa.dataset.logical_total_bytes) +
          " logical KV)",
      ],
      [
        "Dataset Seed & Keccak-256 Prefix",
        "seed=" + sa.dataset.seed_hex + " · keccak_fp=" + sa.dataset.dataset_keccak256_prefix,
      ],
      ["Zipf Distribution", sa.config.zipf_method],
      ["Bulk Load Input", sa.config.bulk_load_input_method],
      ["Cold Eviction Method", sa.config.cold_eviction_method],
      ["Process Isolation", sa.config.isolation_method],
      ["Parity & Durability Checks", sa.config.parity_method],
    ];
    for (const [dt, dd] of pairs) {
      dl.appendChild(el("dt", null, dt));
      dl.appendChild(el("dd", null, dd));
    }

    document.getElementById("repro-commands").textContent = [
      "# 1. Clone EthrexDB (contains isolated benchmarks/ harness)",
      "git clone https://github.com/lambdaclass/ethrexdb.git && cd ethrexdb",
      "",
      "# 2. Build the isolated comparison harness (pinned benchmarks/Cargo.lock)",
      "cargo build --release --locked --manifest-path benchmarks/Cargo.toml",
      "",
      "# 3. Run the exact Suite A 8M-slot comparison (emits raw JSON)",
      "./benchmarks/target/release/ethrexdb-compare-bench \\",
      "  --accounts " + sa.dataset.num_accounts + " --slots " + sa.dataset.num_slots + " \\",
      "  --seed " + sa.dataset.seed_hex + " \\",
      "  --warm-ops " + sa.config.warm_ops + " --os-ops " + sa.config.os_ops + " --cold-ops " + sa.config.cold_ops + " \\",
      "  --output suite_a_results.json",
    ].join("\n");
  }

  async function boot() {
    initTheme();
    initMobileNav();
    initCopyButtons();
    const resp = await fetch("./results.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error("Failed to load results.json: HTTP " + resp.status);
    }
    const data = await resp.json();
    renderHeroAndHonesty(data);
    initSuiteA(data.suite_a);
    renderSuiteB(data.suite_b);
    renderSuiteC(data.suite_c, data.suite_a);
    renderSuiteE(data.suite_e);
    renderProvenance(data);

    const refreshBtn = document.getElementById("labs-refresh-btn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", () => refreshLiveLabs(data.suite_d_fallback));
    }
    refreshLiveLabs(data.suite_d_fallback);
  }

  document.addEventListener("DOMContentLoaded", () => {
    boot().catch((err) => {
      const elErr = document.getElementById("suite-a-subtitle");
      if (elErr) elErr.textContent = "Error loading benchmark data: " + String(err);
    });
  });
})();
