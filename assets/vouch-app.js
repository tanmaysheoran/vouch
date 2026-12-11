/* Vouch interactive workbench controller.
   Implements Emil Kowalski's interaction patterns (clip-path seamless tab pills,
   blur-masked state crossfades, instant-subsequent tooltips, interruptible copy feedback)
   plus lazy-mounted Apache ECharts formula back-testing chart with crisp SVG fallback. */

(() => {
  'use strict';

  const reducedMotion = () =>
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ------------------------------------------------------------------
     0. Theme switcher (defaults to system preference, persists manual toggle)
     ------------------------------------------------------------------ */
  const rootEl = document.documentElement;
  const themeColorMeta = document.querySelector('meta[name="theme-color"]');
  const themeBtn = document.getElementById('theme-toggle');
  const systemDarkMQ = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  function applyTheme(theme, persist = false) {
    const next = theme === 'dark' ? 'dark' : 'light';
    rootEl.dataset.theme = next;
    rootEl.dataset.tone = next;
    if (themeColorMeta) themeColorMeta.setAttribute('content', next === 'dark' ? '#0b0c0e' : '#eef0f3');
    if (themeBtn) {
      themeBtn.setAttribute('aria-label', next === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
      themeBtn.setAttribute('title', next === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
      themeBtn.setAttribute('aria-pressed', next === 'dark' ? 'true' : 'false');
    }
    if (persist) {
      try { localStorage.setItem('vouch-theme', next); } catch {}
    }
    window.dispatchEvent(new CustomEvent('vouch-theme-change', { detail: { theme: next } }));
  }

  let savedTheme = null;
  try { savedTheme = localStorage.getItem('vouch-theme'); } catch {}
  const initialTheme = (savedTheme === 'light' || savedTheme === 'dark')
    ? savedTheme
    : (systemDarkMQ && systemDarkMQ.matches ? 'dark' : 'light');
  applyTheme(initialTheme, false);

  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const next = rootEl.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme(next, true);
    });
  }

  if (systemDarkMQ && typeof systemDarkMQ.addEventListener === 'function') {
    systemDarkMQ.addEventListener('change', e => {
      let manual = null;
      try { manual = localStorage.getItem('vouch-theme'); } catch {}
      if (manual !== 'light' && manual !== 'dark') {
        applyTheme(e.matches ? 'dark' : 'light', false);
      }
    });
  }

  /* ------------------------------------------------------------------
     1. Emil Kowalski clip-path seamless tab track
     ------------------------------------------------------------------ */
  function initClipTabs(container, onSelect) {
    if (!container) return;
    const buttons = [...container.querySelectorAll('.emil-tabs__btn')];
    const overlay = container.querySelector('.emil-tabs__overlay');
    if (!buttons.length || !overlay) return;

    function syncClip(activeBtn, instant = false) {
      const box = overlay.getBoundingClientRect();
      const btn = activeBtn.getBoundingClientRect();
      if (!box.width) return;
      const left = Math.max(0, btn.left - box.left);
      const right = Math.max(0, box.right - btn.right);
      if (instant) overlay.style.transitionDuration = '0ms';
      overlay.style.clipPath = `inset(0 ${right.toFixed(1)}px 0 ${left.toFixed(1)}px round 3px)`;
      if (instant) {
        void overlay.offsetWidth;
        overlay.style.transitionDuration = '';
      }
    }

    function activate(btn, triggerCallback = true) {
      buttons.forEach(b => {
        const on = b === btn;
        b.setAttribute('aria-selected', on ? 'true' : 'false');
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      syncClip(btn);
      if (triggerCallback && onSelect) onSelect(btn.dataset.tab || btn.dataset.scenario || btn.dataset.cmd || btn.dataset.provider || btn.dataset.formula || btn.dataset.filter || btn.dataset.stage || btn.dataset.bench);
    }

    buttons.forEach(btn => {
      btn.addEventListener('click', () => activate(btn, true));
    });

    const initial = buttons.find(b => b.getAttribute('aria-selected') === 'true' || b.getAttribute('aria-pressed') === 'true') || buttons[0];
    if (initial) {
      requestAnimationFrame(() => syncClip(initial, true));
      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(() => syncClip(
          buttons.find(b => b.getAttribute('aria-selected') === 'true' || b.getAttribute('aria-pressed') === 'true') || initial,
          true
        ));
      }
    }

    window.addEventListener('resize', () => {
      const current = buttons.find(b => b.getAttribute('aria-selected') === 'true' || b.getAttribute('aria-pressed') === 'true') || buttons[0];
      if (current) syncClip(current, true);
    });

    return {
      selectByValue(val) {
        const target = buttons.find(b =>
          b.dataset.scenario === val || b.dataset.tab === val || b.dataset.formula === val
        );
        if (target) activate(target, false);
      }
    };
  }

  /* Helper: subtle blur-masked crossfade for state swaps */
  function swapWithBlur(el, updateFn) {
    if (!el) return;
    if (reducedMotion()) {
      updateFn();
      return;
    }
    el.classList.add('is-swapping');
    window.setTimeout(() => {
      updateFn();
      el.classList.remove('is-swapping');
    }, 95);
  }

  /* ------------------------------------------------------------------
     2. Hero Source-to-Ledger Verifier
     ------------------------------------------------------------------ */
  const heroScenarios = {
    assets: {
      source: 'staging.nodes -> core.metric_observations',
      page: 'page 42 · USD · millions',
      code: 'total_assets · 2025-12-31 (instant)',
      val: '$148,920,000,000',
      badge: 'Level 2 · Tied',
      badgeClass: 'v-badge is-tied',
      warn: false,
      checks: [
        ['quote', 'from_cell', 'ok'],
        ['page', 'p.42', 'ok'],
        ['on_page', 'passed', 'ok'],
        ['table_total', '0.00%', 'ok'],
        ['formula', 'passed', 'ok'],
        ['currency', 'USD', 'ok']
      ],
      proof: 'Active formula (Decimal AST): total_assets == total_current_assets + total_non_current_assets | 62,480 + 86,440 = 148,920'
    },
    opex: {
      source: 'staging.nodes -> core.metric_observations',
      page: 'page 42 · USD · millions',
      code: 'operating_expenses · FY2025 (duration)',
      val: '-$18,420,000,000',
      badge: 'Level 2 · Tied',
      badgeClass: 'v-badge is-tied',
      warn: false,
      checks: [
        ['quote', 'from_cell', 'ok'],
        ['page', 'p.42', 'ok'],
        ['on_page', 'passed', 'ok'],
        ['table_total', 'passed', 'ok'],
        ['formula', 'n/a', 'ok'],
        ['currency', 'USD', 'ok']
      ],
      proof: 'Deterministic cell parse: "(18,420)" + scale(millions) -> Decimal("-18420000000") | Footnote marker stripped cleanly.'
    },
    quarantine: {
      source: 'staging.raw_extractions · needs_human_review = true',
      page: 'page 42 · scanned_page · vision retry',
      code: 'adjusted_ebitda · FY2025 (duration)',
      val: '41,205 (held)',
      badge: 'Quarantined',
      badgeClass: 'v-badge is-review',
      warn: true,
      checks: [
        ['quote', 'from_cell', 'ok'],
        ['page', 'p.42', 'ok'],
        ['on_page', 'image', 'warn'],
        ['table_total', 'delta 1.8%', 'fail'],
        ['formula', 'skipped', 'warn'],
        ['currency', 'USD', 'ok']
      ],
      proof: 'Held in /api/v1/review for human sign-off. Unverified extractions never promote into core.metric_observations.'
    }
  };

  const heroTabCtrl = initClipTabs(document.getElementById('hero-tabs'), applyHeroScenario);

  function applyHeroScenario(key) {
    const s = heroScenarios[key];
    if (!s) return;
    document.querySelectorAll('#hero-stmt tbody tr').forEach(row => {
      const match = row.dataset.scenario === key && (key !== 'assets' || row.classList.contains('is-total'));
      row.classList.toggle('is-active', match);
      row.classList.toggle('is-warn', match && s.warn);
    });
    const pane = document.getElementById('hero-ledger-pane');
    swapWithBlur(pane, () => {
      document.getElementById('h-source').textContent = s.source;
      document.getElementById('h-page').textContent = s.page;
      document.getElementById('h-code').textContent = s.code;
      document.getElementById('h-val').textContent = s.val;
      const badge = document.getElementById('h-badge');
      badge.textContent = s.badge;
      badge.className = s.badgeClass;
      document.getElementById('h-checks').innerHTML = s.checks
        .map(c => `<div class="v-chip"><span>${c[0]}</span><span class="${c[2]}">${c[1]}</span></div>`)
        .join('');
      const proof = document.getElementById('h-proof');
      proof.textContent = s.proof;
      proof.className = s.warn ? 'v-proof is-warn' : 'v-proof';
    });
  }

  document.querySelectorAll('#hero-stmt tbody tr').forEach(row => {
    row.addEventListener('click', () => {
      const key = row.dataset.scenario;
      if (heroTabCtrl) heroTabCtrl.selectByValue(key);
      applyHeroScenario(key);
    });
  });

  /* ------------------------------------------------------------------
     3. YAML Provider Switcher
     ------------------------------------------------------------------ */
  const yamlConfigs = {
    azure: [
      '# config/models.yaml — Azure AI Foundry (default)',
      'llm:',
      '  primary_model: openai/gpt-6.2-sol',
      '  fallback_reasoning_model: openai/gpt-6.2-sol',
      '  vision_model: openai/gpt-6.2-sol',
      '  formula_inference_model: openai/gpt-6.2-sol',
      '  api_base: https://your-endpoint.openai.azure.com/openai/v1',
      '  api_key_env: AZURE_AI_API_KEY',
      '',
      'embeddings:',
      '  provider: azure_foundry',
      '  model: text-embedding-3-large',
      '  dimensions: 1536'
    ].join('\n'),
    anthropic: [
      '# config/models.yaml — Anthropic Claude + OpenAI vectors',
      'llm:',
      '  primary_model: anthropic/claude-sonnet-4-20250514',
      '  fallback_reasoning_model: anthropic/claude-sonnet-4-20250514',
      '  vision_model: anthropic/claude-sonnet-4-20250514',
      '  formula_inference_model: anthropic/claude-sonnet-4-20250514',
      '  api_key_env: ANTHROPIC_API_KEY',
      '',
      'embeddings:',
      '  provider: openai_compatible',
      '  model: text-embedding-3-small',
      '  dimensions: 1536'
    ].join('\n'),
    ollama: [
      '# config/models.yaml — 100% local Ollama + FastEmbed CPU',
      'llm:',
      '  primary_model: ollama/qwen2.5:14b',
      '  fallback_reasoning_model: ollama/qwen2.5:14b',
      '  vision_model: ollama/qwen2.5vl:7b',
      '  formula_inference_model: ollama/qwen2.5:14b',
      '  api_base: http://host.docker.internal:11434',
      '  api_key_env: null',
      '',
      'embeddings:',
      '  provider: local_fastembed',
      '  model: BAAI/bge-small-en-v1.5',
      '  dimensions: 384'
    ].join('\n'),
    gemini: [
      '# config/models.yaml — Google Gemini via LiteLLM',
      'llm:',
      '  primary_model: gemini/gemini-2.5-pro',
      '  fallback_reasoning_model: gemini/gemini-2.5-pro',
      '  vision_model: gemini/gemini-2.5-pro',
      '  formula_inference_model: gemini/gemini-2.5-flash',
      '  api_key_env: GEMINI_API_KEY',
      '',
      'embeddings:',
      '  provider: litellm',
      '  model: gemini/text-embedding-004',
      '  dimensions: 768'
    ].join('\n')
  };

  initClipTabs(document.getElementById('yaml-tabs'), key => {
    const pre = document.getElementById('yaml-code');
    swapWithBlur(pre, () => {
      pre.textContent = yamlConfigs[key] || '';
    });
  });

  /* ------------------------------------------------------------------
     4. Quickstart Terminal Tabs
     ------------------------------------------------------------------ */
  const quickstartCmds = {
    docker: [
      'git clone https://github.com/tanmaysheoran/vouch.git',
      'cd vouch && cp .env.example .env',
      '',
      '# Start PostgreSQL 16 + pgvector, migrations, Rust ingestor, FastAPI, and worker',
      'docker compose up --build -d',
      '',
      '# Confirm pgvector health, embedding dimensions, and queue counts',
      'curl -sf http://localhost:8000/health | python3 -m json.tool'
    ].join('\n'),
    ingest: [
      '# Ingest PDFs or statement images (.pdf, .png, .jpg, .webp)',
      'curl -sf -X POST http://localhost:8000/api/v1/ingest \\',
      '  -F "files=@annual_report.pdf" | python3 -m json.tool',
      '',
      '# Poll until all documents reach mapped or failed',
      'curl -sf http://localhost:8000/api/v1/batches/<batch_id> | python3 -m json.tool',
      '',
      '# Query verified ledger facts with source page provenance',
      'curl -sf "http://localhost:8000/api/v1/data?min_verification_level=1&include_provenance=true"'
    ].join('\n'),
    export: [
      '# Flat CSV of verified observations',
      'curl -o vouch.csv "http://localhost:8000/api/v1/export?format=csv&min_verification_level=1"',
      '',
      '# Frictionless Data Package ZIP (CSV + datapackage.json)',
      'curl -o vouch.zip "http://localhost:8000/api/v1/export?format=csv&include_schema=true"',
      '',
      '# Multi-tab Excel workbook and landscape executive PDF',
      'curl -o vouch.xlsx "http://localhost:8000/api/v1/export?format=xlsx"',
      'curl -o vouch.pdf  "http://localhost:8000/api/v1/export?format=pdf&min_verification_level=1"'
    ].join('\n'),
    eval: [
      '# Run isolated Rust + Python unit, migration, API, and E2E tests',
      'make test',
      '',
      '# Deterministic offline accuracy evaluation on synthetic fixtures',
      'make eval',
      '',
      '# Replay recorded LLM + embedding cassettes offline at zero API spend',
      'python3 eval/harness.py run --mode mock --suites original --replay data/eval_runs/<run-id>/cassettes/original'
    ].join('\n')
  };

  initClipTabs(document.getElementById('term-tabs'), key => {
    const pre = document.getElementById('term-code');
    swapWithBlur(pre, () => {
      pre.textContent = quickstartCmds[key] || '';
    });
  });

  /* ------------------------------------------------------------------
     5. Interruptible Copy Buttons (check glyph swap for 1.8s)
     ------------------------------------------------------------------ */
  document.querySelectorAll('[data-copy-target]').forEach(btn => {
    let timer = null;
    btn.addEventListener('click', () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target || !navigator.clipboard) return;
      navigator.clipboard.writeText(target.textContent || '').then(() => {
        btn.classList.add('is-copied');
        const label = btn.querySelector('span');
        if (label) label.textContent = 'Copied';
        clearTimeout(timer);
        timer = setTimeout(() => {
          btn.classList.remove('is-copied');
          if (label) label.textContent = 'Copy';
        }, 1800);
      });
    });
  });

  /* ------------------------------------------------------------------
     6. API Route Filter
     ------------------------------------------------------------------ */
  initClipTabs(document.getElementById('api-tabs'), cat => {
    document.querySelectorAll('#api-list .v-api-row').forEach(row => {
      row.hidden = cat !== 'all' && row.dataset.cat !== cat;
    });
  });

  /* ------------------------------------------------------------------
     7. Emil Instant-Subsequent Provenance Tooltips
     ------------------------------------------------------------------ */
  const tipWraps = [...document.querySelectorAll('.v-tip-wrap')];
  let anyTipOpen = false;
  let openDelayTimer = null;
  let closeGroupTimer = null;

  tipWraps.forEach(wrap => {
    const btn = wrap.querySelector('.v-tip-btn');
    if (!btn) return;

    const show = () => {
      clearTimeout(closeGroupTimer);
      clearTimeout(openDelayTimer);
      if (anyTipOpen) {
        wrap.dataset.instant = 'true';
        wrap.dataset.open = 'true';
      } else {
        wrap.dataset.instant = 'false';
        openDelayTimer = setTimeout(() => {
          wrap.dataset.open = 'true';
          anyTipOpen = true;
        }, 160);
      }
    };

    const hide = () => {
      clearTimeout(openDelayTimer);
      wrap.dataset.open = 'false';
      closeGroupTimer = setTimeout(() => {
        if (!tipWraps.some(w => w.dataset.open === 'true')) anyTipOpen = false;
      }, 280);
    };

    wrap.addEventListener('mouseenter', show);
    wrap.addEventListener('mouseleave', hide);
    btn.addEventListener('focus', () => {
      wrap.dataset.instant = anyTipOpen ? 'true' : 'false';
      wrap.dataset.open = 'true';
      anyTipOpen = true;
    });
    btn.addEventListener('blur', hide);
    btn.addEventListener('click', () => {
      const open = wrap.dataset.open === 'true';
      tipWraps.forEach(w => { w.dataset.open = 'false'; });
      wrap.dataset.open = open ? 'false' : 'true';
      anyTipOpen = !open;
    });
  });

  /* ------------------------------------------------------------------
     8. Apache ECharts Formula Reconciliation & Back-Test Chart
        (Lazy-mounted when section nears viewport; crisp SVG fallback kept)
     ------------------------------------------------------------------ */
  const formulaSeries = {
    assets: {
      meta: 'total_assets == current_assets + non_current_assets · 5/5 periods passed (100%)',
      years: ['FY2021', 'FY2022', 'FY2023', 'FY2024', 'FY2025'],
      reported: [118.4, 126.9, 134.2, 140.01, 148.92],
      computed: [118.4, 126.9, 134.2, 140.01, 148.92],
      unit: '$B',
      ast: [
        '<span class="tok-c"># SafeFormulaEvaluator · Decimal AST (no eval())</span>',
        '<span class="tok-k">target</span>:     <span class="tok-g">total_assets</span>',
        '<span class="tok-k">expression</span>: <span class="tok-a">total_current_assets + total_non_current_assets</span>',
        '<span class="tok-k">pass_rate</span>:  <span class="tok-g">100.0%</span>  <span class="tok-c">(5/5 grain-matched filings >= 95% bar)</span>',
        '<span class="tok-k">override</span>:   PATCH /api/v1/formulas/{id}/override'
      ].join('\n')
    },
    gross: {
      meta: 'gross_profit == revenue - cost_of_revenue · 5/5 periods passed (100%)',
      years: ['FY2021', 'FY2022', 'FY2023', 'FY2024', 'FY2025'],
      reported: [34.1, 38.6, 41.9, 45.2, 49.8],
      computed: [34.1, 38.6, 41.9, 45.2, 49.8],
      unit: '$B',
      ast: [
        '<span class="tok-c"># SafeFormulaEvaluator · Decimal AST (no eval())</span>',
        '<span class="tok-k">target</span>:     <span class="tok-g">gross_profit</span>',
        '<span class="tok-k">expression</span>: <span class="tok-a">revenue - cost_of_revenue</span>',
        '<span class="tok-k">pass_rate</span>:  <span class="tok-g">100.0%</span>  <span class="tok-c">(5/5 grain-matched filings >= 95% bar)</span>',
        '<span class="tok-k">tolerance</span>:  0.01% relative · entity + USD + duration'
      ].join('\n')
    },
    margin: {
      meta: 'operating_income == gross_profit - operating_expenses · 5/5 passed (100%)',
      years: ['FY2021', 'FY2022', 'FY2023', 'FY2024', 'FY2025'],
      reported: [19.4, 22.8, 25.1, 28.31, 31.38],
      computed: [19.4, 22.8, 25.1, 28.31, 31.38],
      unit: '$B',
      ast: [
        '<span class="tok-c"># SafeFormulaEvaluator · Decimal AST (no eval())</span>',
        '<span class="tok-k">target</span>:     <span class="tok-g">operating_income</span>',
        '<span class="tok-k">expression</span>: <span class="tok-a">gross_profit - abs(operating_expenses)</span>',
        '<span class="tok-k">pass_rate</span>:  <span class="tok-g">100.0%</span>  <span class="tok-c">(parenthetical negatives normalized in code)</span>',
        '<span class="tok-k">whitelisted</span>: + - * / abs min max round sum'
      ].join('\n')
    }
  };

  let currentFormulaKey = 'assets';
  let chartInstance = null;

  function renderEChart(key) {
    const data = formulaSeries[key];
    if (!data) return;
    const metaEl = document.getElementById('formula-chart-meta');
    const astEl = document.getElementById('formula-ast-code');
    if (metaEl) metaEl.textContent = data.meta;
    if (astEl) swapWithBlur(astEl, () => { astEl.innerHTML = data.ast; });

    if (!chartInstance) return;
    chartInstance.setOption({
      animation: !reducedMotion(),
      animationDuration: 360,
      animationEasing: 'cubicOut',
      grid: { top: 28, right: 18, bottom: 30, left: 46 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#0b0c0e',
        borderColor: 'rgba(255,255,255,0.16)',
        textStyle: { color: '#eef0f3', fontFamily: '"DM Mono", monospace', fontSize: 12 },
        formatter: params => {
          const r = params[0];
          const c = params[1];
          return `<strong>${r.axisValue}</strong><br/>Printed cell: ${r.value}${data.unit}<br/>AST computed: ${c.value}${data.unit}<br/><span style="color:#86efac">Delta: 0.00% (Tied)</span>`;
        }
      },
      legend: {
        right: 8,
        top: 0,
        itemWidth: 10,
        itemHeight: 10,
        textStyle: { color: '#9ba3b0', fontFamily: '"DM Mono", monospace', fontSize: 11 }
      },
      xAxis: {
        type: 'category',
        data: data.years,
        axisLine: { lineStyle: { color: 'rgba(255,255,255,0.12)' } },
        axisLabel: { color: '#9ba3b0', fontFamily: '"DM Mono", monospace', fontSize: 11 }
      },
      yAxis: {
        type: 'value',
        splitLine: { lineStyle: { color: 'rgba(255,255,255,0.07)' } },
        axisLabel: { color: '#9ba3b0', fontFamily: '"DM Mono", monospace', fontSize: 11, formatter: `{value}${data.unit}` }
      },
      series: [
        {
          name: 'Printed PDF cell',
          type: 'bar',
          barMaxWidth: 26,
          itemStyle: { color: '#1f2de6', borderRadius: [3, 3, 0, 0] },
          data: data.reported
        },
        {
          name: 'Decimal AST sum',
          type: 'line',
          symbol: 'circle',
          symbolSize: 8,
          itemStyle: { color: '#4ade80', borderColor: '#0b0c0e', borderWidth: 2 },
          lineStyle: { color: '#4ade80', width: 2 },
          data: data.computed
        }
      ]
    });
  }

  initClipTabs(document.getElementById('formula-tabs'), key => {
    currentFormulaKey = key;
    renderEChart(key);
  });

  function mountChartWhenVisible() {
    const host = document.getElementById('formula-chart');
    if (!host) return;
    const init = () => {
      if (chartInstance || typeof window.echarts === 'undefined') return;
      const fallback = host.querySelector('.v-chart-fallback');
      if (fallback) fallback.remove();
      chartInstance = window.echarts.init(host, null, { renderer: 'svg' });
      renderEChart(currentFormulaKey);
      window.addEventListener('resize', () => { if (chartInstance) chartInstance.resize(); });
    };

    if (typeof window.echarts !== 'undefined') {
      init();
    } else {
      window.addEventListener('echarts-ready', init, { once: true });
    }
  }

  const verifySec = document.getElementById('verification');
  if (verifySec && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting)) {
        io.disconnect();
        mountChartWhenVisible();
      }
    }, { rootMargin: '200px' });
    io.observe(verifySec);
  } else {
    mountChartWhenVisible();
  }

  /* ------------------------------------------------------------------
     9. Architecture page: Rust Lane 1 interactive stage inspector
     ------------------------------------------------------------------ */
  const rustStages = {
    parse: {
      file: 'rust-ingestor/src/parser.rs · table_layout.rs',
      title: 'Reconstructs pipe-tables and catches scanned pages',
      desc: 'Workers claim pending documents via PostgreSQL FOR UPDATE SKIP LOCKED and parse pages in parallel with Rayon. pdf_oxide reconstructs multi-column tables into clean Markdown pipe-tables, pdfimages detects embedded figures, and pdftoppm renders near-empty or scanned pages for downstream vision fallback.',
      tags: ['pdf_oxide', 'rayon pool', 'pdfimages -list', 'pdftoppm 130 DPI', 'SHA-256 dedup'],
      code: [
        '<span class="tok-c">// rust-ingestor/src/main.rs -> parser.rs</span>',
        '<span class="tok-k">claim</span>:  SELECT doc_id FROM staging.documents',
        '        WHERE status = \'pending\' FOR UPDATE SKIP LOCKED;',
        '<span class="tok-k">parse</span>:  pdf_oxide layout -> pipe-table merge',
        '        near-empty page  -> node_type = \'scanned_page\'',
        '        embedded chart   -> node_type = \'image_figure\'',
        '<span class="tok-k">write</span>:  500-row bulk UNNEST insert -> status = \'parsed\''
      ].join('\n')
    },
    filter: {
      file: 'rust-ingestor/src/filter.rs',
      title: 'Eliminates zero-digit boilerplate before embedding',
      desc: 'Annual reports and SEC 10-Ks contain hundreds of pages of legal disclaimers, governance prose, and marketing copy with no financial figures. Lane 1 drops zero-digit narrative blocks while preserving +/- 2 sentence windows around every financial value so scale captions and qualifiers stay intact.',
      tags: ['zero-digit drop', '+/- 2 sentence window', 'scale captions preserved', 'reading_order'],
      code: [
        '<span class="tok-c">// rust-ingestor/src/filter.rs</span>',
        '<span class="tok-k">drop</span>:   prose paragraphs containing 0 digits &amp; no financial cue',
        '<span class="tok-k">keep</span>:   all table nodes, footnotes, scanned_page, image_figure',
        '<span class="tok-k">window</span>: +/- 2 sentences around numeric prose statements',
        '<span class="tok-k">result</span>: 6,191 stress-corpus pages -> 47,358 typed nodes'
      ].join('\n')
    },
    graph: {
      file: 'rust-ingestor/src/graph.rs',
      title: 'Builds structural edges across pages and footnotes',
      desc: 'Tables frequently span consecutive pages without repeating column headers, and critical scale or accounting policy caveats live in distant footnotes. Lane 1 links nodes with directed CONTAINS, CONTINUES_TABLE, and REFERENCES_FOOTNOTE edges so Python retrieval pulls 1-hop context deterministically.',
      tags: ['CONTAINS', 'CONTINUES_TABLE', 'REFERENCES_FOOTNOTE', '1-hop expansion'],
      code: [
        '<span class="tok-c">// rust-ingestor/src/graph.rs</span>',
        '<span class="tok-k">edge</span>:   section   --[CONTAINS]------------> table / prose',
        '<span class="tok-k">edge</span>:   table(p42)--[CONTINUES_TABLE]-----> table(p43)',
        '<span class="tok-k">edge</span>:   table(p42)--[REFERENCES_FOOTNOTE]-> footnote(Note 14)',
        '<span class="tok-k">stress</span>: 38,546 structural edges persisted across 31 filings'
      ].join('\n')
    },
    embed: {
      file: 'rust-ingestor/src/embeddings.rs · db.rs',
      title: 'Computes pluggable batch vectors with Rust/Python parity',
      desc: 'Nodes are embedded in 64-item batches bounded by a global concurrency semaphore, supporting Azure AI Foundry (1536-dim), local CPU ONNX FastEmbed (384-dim), Ollama, and OpenAI-compatible endpoints. Identical text-hash replay keys keep Rust and Python embedding caches in lockstep.',
      tags: ['batch_size 64', 'Semaphore(10)', 'fastembed ONNX', 'azure_foundry', 'HNSW VECTOR'],
      code: [
        '<span class="tok-c">// rust-ingestor/src/embeddings.rs -> db.rs</span>',
        '<span class="tok-k">providers</span>: azure_foundry | local_fastembed | ollama | litellm',
        '<span class="tok-k">dedup</span>:     embed unique node strings once per filing',
        '<span class="tok-k">insert</span>:    UNNEST($1::uuid[], $2::vector[]) in 500-row chunks',
        '<span class="tok-k">index</span>:     pgvector HNSW cosine distance (staging + core)'
      ].join('\n')
    }
  };

  initClipTabs(document.getElementById('rust-stage-tabs'), key => {
    const st = rustStages[key];
    if (!st) return;
    const body = document.getElementById('rust-stage-body');
    const fileEl = document.getElementById('rust-stage-file');
    if (fileEl) fileEl.textContent = st.file;
    swapWithBlur(body, () => {
      const t = document.getElementById('rust-stage-title');
      const d = document.getElementById('rust-stage-desc');
      const tags = document.getElementById('rust-stage-tags');
      const code = document.getElementById('rust-stage-code');
      if (t) t.textContent = st.title;
      if (d) d.textContent = st.desc;
      if (tags) tags.innerHTML = st.tags.map(x => `<span>${x}</span>`).join('');
      if (code) code.innerHTML = st.code;
    });
  });

  /* ------------------------------------------------------------------
     10. Benchmarks page: Interactive Apache ECharts (Track A + Track B)
     ------------------------------------------------------------------ */
  let benchHeroChart = null;
  let benchHeroKey = 'sec_recall';
  let benchCorpusChart = null;
  let benchCorpusKey = 'samples';

  const benchHeroViews = {
    sec_recall: {
      meta: 'Apple 10-K (80p), 3M 10-K (168p), Wipro 20-F (197p) · 253 SEC XBRL facts',
      option: {
        grid: { top: 34, right: 20, bottom: 30, left: 46 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        legend: { right: 10, top: 0, textStyle: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 } },
        xAxis: {
          type: 'category',
          data: ['Apple 10-K (80p)', '3M 10-K (168p)', 'Wipro 20-F (197p)', 'Combined (445p)'],
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          max: 100,
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11, formatter: '{value}%' },
          splitLine: { lineStyle: { color: 'rgba(11,12,14,0.08)' } }
        },
        series: [
          { name: 'Whole-doc LLM', type: 'bar', barMaxWidth: 22, itemStyle: { color: '#cbd5e1', borderRadius: [2, 2, 0, 0] }, data: [0, 0, 0, 0] },
          { name: 'Chunked LLM', type: 'bar', barMaxWidth: 22, itemStyle: { color: '#64748b', borderRadius: [2, 2, 0, 0] }, data: [18.4, 0, 3.8, 7.1] },
          { name: 'Vouch pipeline', type: 'bar', barMaxWidth: 22, itemStyle: { color: '#1f2de6', borderRadius: [2, 2, 0, 0] }, data: [92.1, 72.2, 4.8, 50.2] }
        ]
      }
    },
    fixtures_f1: {
      meta: 'Controlled synthetic fixtures · 10 filings, 100 ground-truth facts (same gpt-6.2-sol model)',
      option: {
        grid: { top: 34, right: 20, bottom: 30, left: 46 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        legend: { right: 10, top: 0, textStyle: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 } },
        xAxis: {
          type: 'category',
          data: ['original F1 (32 facts)', 'original Exact %', 'new F1 (68 facts)', 'new Exact %'],
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          max: 100,
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11, formatter: '{value}%' },
          splitLine: { lineStyle: { color: 'rgba(11,12,14,0.08)' } }
        },
        series: [
          { name: 'Direct LLM', type: 'bar', barMaxWidth: 28, itemStyle: { color: '#64748b', borderRadius: [2, 2, 0, 0] }, data: [97.0, 96.9, 61.2, 60.3] },
          { name: 'Vouch (3-run mean)', type: 'bar', barMaxWidth: 28, itemStyle: { color: '#1f2de6', borderRadius: [2, 2, 0, 0] }, data: [99.5, 100.0, 86.2, 85.8] }
        ]
      }
    },
    large_tokens: {
      meta: 'Estimated raw PDF text tokens vs. Vouch bundled prompt tokens (in thousands)',
      option: {
        grid: { top: 34, right: 20, bottom: 30, left: 54 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        legend: { right: 10, top: 0, textStyle: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 } },
        xAxis: {
          type: 'category',
          data: ['Santander 1,031p', 'Infosys 383p', 'Reliance 147p', 'CalPERS 254p', 'ADB 258p'],
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11, formatter: '{value}k' },
          splitLine: { lineStyle: { color: 'rgba(11,12,14,0.08)' } }
        },
        series: [
          {
            name: 'Raw PDF text',
            type: 'bar',
            barMaxWidth: 24,
            itemStyle: { color: '#94a3b8', borderRadius: [2, 2, 0, 0] },
            data: [1000, 326, 249, 180, 151],
            markLine: {
              symbol: 'none',
              lineStyle: { color: '#b91c1c', type: 'dashed' },
              label: { color: '#b91c1c', fontFamily: '"DM Mono", monospace', fontSize: 10, formatter: '128k window' },
              data: [{ yAxis: 128 }]
            }
          },
          { name: 'Vouch prompt tokens', type: 'bar', barMaxWidth: 24, itemStyle: { color: '#1f2de6', borderRadius: [2, 2, 0, 0] }, data: [106.5, 115.6, 112.9, 102.4, 79.4] }
        ]
      }
    }
  };

  const benchCorpusViews = {
    samples: {
      meta: 'Raw pdftotext tokens vs. Vouch prompt tokens (incl. retries) across sample_pdfs/',
      option: {
        grid: { top: 34, right: 20, bottom: 30, left: 52 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        legend: { right: 8, top: 0, textStyle: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 } },
        xAxis: {
          type: 'category',
          data: ['Infosys (383p)', 'Reliance (147p)', 'CalPERS (254p)', 'ADB (258p)', 'MFF* (93p)'],
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11, formatter: '{value}k' },
          splitLine: { lineStyle: { color: 'rgba(11,12,14,0.08)' } }
        },
        series: [
          {
            name: 'Raw PDF text',
            type: 'bar',
            barMaxWidth: 26,
            itemStyle: { color: '#94a3b8', borderRadius: [2, 2, 0, 0] },
            data: [326, 249, 180, 151, 53],
            markLine: {
              symbol: 'none',
              lineStyle: { color: '#b91c1c', type: 'dashed' },
              label: { color: '#b91c1c', fontFamily: '"DM Mono", monospace', fontSize: 10, formatter: '128k' },
              data: [{ yAxis: 128 }]
            }
          },
          { name: 'Vouch prompt', type: 'bar', barMaxWidth: 26, itemStyle: { color: '#1f2de6', borderRadius: [2, 2, 0, 0] }, data: [115.6, 112.9, 102.4, 79.4, 222.3] }
        ]
      }
    },
    stress_levels: {
      meta: 'stress-step5: 31 filings, 6,191 pages, 15,953 normalized rows, 0 failed docs (922.3s)',
      option: {
        grid: { top: 34, right: 20, bottom: 30, left: 56 },
        tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
        xAxis: {
          type: 'category',
          data: ['Level 2 Tied', 'Level 1 Verified', 'Level 0 Flagged', 'Rejected in code', 'Quarantined'],
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          axisLabel: { color: '#5d6470', fontFamily: '"DM Mono", monospace', fontSize: 11 },
          splitLine: { lineStyle: { color: 'rgba(11,12,14,0.08)' } }
        },
        series: [
          {
            name: 'Count',
            type: 'bar',
            barMaxWidth: 38,
            data: [
              { value: 1191, itemStyle: { color: '#15803d', borderRadius: [3, 3, 0, 0] } },
              { value: 6089, itemStyle: { color: '#1f2de6', borderRadius: [3, 3, 0, 0] } },
              { value: 8673, itemStyle: { color: '#94a3b8', borderRadius: [3, 3, 0, 0] } },
              { value: 203, itemStyle: { color: '#b45309', borderRadius: [3, 3, 0, 0] } },
              { value: 36, itemStyle: { color: '#b91c1c', borderRadius: [3, 3, 0, 0] } }
            ]
          }
        ]
      }
    }
  };

  function themePaletteForCharts() {
    const dark = rootEl.dataset.theme === 'dark';
    return {
      text: dark ? '#98a0ad' : '#5d6470',
      grid: dark ? 'rgba(255,255,255,0.08)' : 'rgba(11,12,14,0.08)',
      vouch: dark ? '#5282ff' : '#1f2de6',
      mutedBar: dark ? '#4b5563' : '#64748b',
      rawBar: dark ? '#64748b' : '#94a3b8',
      wholeBar: dark ? '#334155' : '#cbd5e1',
      limit: dark ? '#f87171' : '#b91c1c',
      tipBg: dark ? '#13161c' : '#0b0c0e'
    };
  }

  function applyChartTheme(opt) {
    const p = themePaletteForCharts();
    const cloned = JSON.parse(JSON.stringify(opt));
    cloned.tooltip = {
      ...(cloned.tooltip || {}),
      backgroundColor: p.tipBg,
      borderColor: 'rgba(255,255,255,0.14)',
      textStyle: { color: '#eef0f3', fontFamily: '"DM Mono", monospace', fontSize: 12 }
    };
    if (cloned.legend && cloned.legend.textStyle) cloned.legend.textStyle.color = p.text;
    if (cloned.xAxis && cloned.xAxis.axisLabel) cloned.xAxis.axisLabel.color = p.text;
    if (cloned.yAxis && cloned.yAxis.axisLabel) cloned.yAxis.axisLabel.color = p.text;
    if (cloned.yAxis && cloned.yAxis.splitLine) cloned.yAxis.splitLine.lineStyle.color = p.grid;
    if (Array.isArray(cloned.series)) {
      cloned.series.forEach(s => {
        if (s.itemStyle && s.itemStyle.color === '#1f2de6') s.itemStyle.color = p.vouch;
        if (s.itemStyle && s.itemStyle.color === '#64748b') s.itemStyle.color = p.mutedBar;
        if (s.itemStyle && s.itemStyle.color === '#94a3b8') s.itemStyle.color = p.rawBar;
        if (s.itemStyle && s.itemStyle.color === '#cbd5e1') s.itemStyle.color = p.wholeBar;
        if (s.markLine) {
          s.markLine.lineStyle.color = p.limit;
          s.markLine.label.color = p.limit;
        }
      });
    }
    return cloned;
  }

  function renderBenchHero(key) {
    const view = benchHeroViews[key];
    if (!view) return;
    const meta = document.getElementById('bench-hero-meta');
    if (meta) meta.textContent = view.meta;
    if (!benchHeroChart) return;
    benchHeroChart.setOption({ animation: !reducedMotion(), animationDuration: 320, ...applyChartTheme(view.option) }, true);
  }

  function renderBenchCorpus(key) {
    const view = benchCorpusViews[key];
    if (!view) return;
    const meta = document.getElementById('bench-corpus-meta');
    if (meta) meta.textContent = view.meta;
    if (!benchCorpusChart) return;
    benchCorpusChart.setOption({ animation: !reducedMotion(), animationDuration: 320, ...applyChartTheme(view.option) }, true);
  }

  window.addEventListener('vouch-theme-change', () => {
    if (benchHeroChart) renderBenchHero(benchHeroKey);
    if (benchCorpusChart) renderBenchCorpus(benchCorpusKey);
  });

  initClipTabs(document.getElementById('bench-hero-tabs'), key => {
    benchHeroKey = key;
    renderBenchHero(key);
  });

  initClipTabs(document.getElementById('bench-corpus-tabs'), key => {
    benchCorpusKey = key;
    renderBenchCorpus(key);
  });

  function mountBenchCharts() {
    if (typeof window.echarts === 'undefined') return;
    const hHost = document.getElementById('bench-hero-chart');
    if (hHost && !benchHeroChart) {
      const fb = hHost.querySelector('.v-chart-fallback');
      if (fb) fb.remove();
      benchHeroChart = window.echarts.init(hHost, null, { renderer: 'svg' });
      renderBenchHero(benchHeroKey);
    }
    const cHost = document.getElementById('bench-corpus-chart');
    if (cHost && !benchCorpusChart) {
      const fb = cHost.querySelector('.v-chart-fallback');
      if (fb) fb.remove();
      benchCorpusChart = window.echarts.init(cHost, null, { renderer: 'svg' });
      renderBenchCorpus(benchCorpusKey);
    }
    window.addEventListener('resize', () => {
      if (benchHeroChart) benchHeroChart.resize();
      if (benchCorpusChart) benchCorpusChart.resize();
    });
  }

  if (document.getElementById('bench-hero-chart') || document.getElementById('bench-corpus-chart')) {
    if (typeof window.echarts !== 'undefined') {
      mountBenchCharts();
    } else {
      window.addEventListener('echarts-ready', mountBenchCharts, { once: true });
    }
  }
})();
