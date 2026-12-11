/* Vouch interactive workbench controller.
   Implements Emil Kowalski's interaction patterns (clip-path seamless tab pills,
   blur-masked state crossfades, instant-subsequent tooltips, interruptible copy feedback)
   plus lazy-mounted Apache ECharts formula back-testing chart with crisp SVG fallback. */

(() => {
  'use strict';

  const reducedMotion = () =>
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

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
      if (triggerCallback && onSelect) onSelect(btn.dataset.tab || btn.dataset.scenario || btn.dataset.cmd || btn.dataset.provider || btn.dataset.formula || btn.dataset.filter);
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
})();
