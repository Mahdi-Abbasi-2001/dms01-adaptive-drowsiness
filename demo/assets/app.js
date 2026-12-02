// Shared helpers for the DMS-01 web app: language (Persian default / English), theme, navigation, Plotly styling.
(function () {
  const store = (k, v) => { try { v === undefined ? null : localStorage.setItem(k, v); } catch (e) {} };
  const read = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const theme = read('dms01-theme');
  if (theme) document.documentElement.dataset.theme = theme;
  let lang = read('dms01-lang') || 'fa';                     // Persian is the default

  function setDir() {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';
  }
  setDir();

  window.DMS = {
    get lang() { return lang; },
    t(key, vars) {
      const d = window.DMS_I18N || {};
      let s = (d[lang] && d[lang][key]) ?? (d.en && d.en[key]) ?? key;
      if (vars) for (const [k, v] of Object.entries(vars)) s = s.split('{' + k + '}').join(v);
      return s;
    },
    // numbers: Persian digits in Persian mode
    num(x, d = 2) {
      if (x == null || Number.isNaN(+x)) return '–';
      return (+x).toLocaleString(lang === 'fa' ? 'fa-IR' : 'en-US', {minimumFractionDigits: d, maximumFractionDigits: d, useGrouping: false});
    },
    pct(x, d = 0) { return x == null ? '–' : DMS.num(100 * x, d) + (lang === 'fa' ? '٪' : '%'); },
    applyI18n(root) {
      (root || document).querySelectorAll('[data-i18n]').forEach(el => { el.textContent = DMS.t(el.dataset.i18n); });
      (root || document).querySelectorAll('[data-i18n-html]').forEach(el => { el.innerHTML = DMS.t(el.dataset.i18nHtml); });
      const t = document.querySelector('title[data-i18n-title]');
      if (t) document.title = DMS.t(t.dataset.i18nTitle) + ' · ' + DMS.t('brand');
    },
    setLang(l) {
      lang = l; store('dms01-lang', l); setDir(); DMS.applyI18n(); DMS.themeBtn();
      window.dispatchEvent(new Event('dms-lang'));
    },
    css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); },
    isDark() {
      const t = document.documentElement.dataset.theme;
      return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    },
    state(s) { return DMS.t('st' + s); },
    status(s) { return s == null ? '–' : DMS.t('ad' + s); },
    stateColor(s) { return DMS.css(['--ok', '--unc', '--check', '--alarm', '--purple'][s] || '--unc'); },
    plotLayout(extra) {
      const fg = DMS.css('--ink'), grid = DMS.css('--rule');
      return Object.assign({
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        font: {color: fg, size: 11, family: DMS.css('--sans')}, margin: {l: 48, r: 10, t: 6, b: 34},
        showlegend: false, hoverlabel: {font: {family: DMS.css('--mono')}}, _grid: grid,
      }, extra || {});
    },
    // the theme button names the mode it switches to, with a sun / moon icon
    themeBtn() {
      const b = document.getElementById('themeBtn');
      if (!b) return;
      const toLight = DMS.isDark();
      const icon = toLight
        ? '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>'
        : '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
      b.innerHTML = icon + '<span>' + DMS.t(toLight ? 'theme_light' : 'theme_dark') + '</span>';
    },
    nav(active) {
      const links = [['index.html', 'nav_overview'], ['replay.html', 'nav_replay'], ['live.html', 'nav_live']];
      const el = document.createElement('header');
      el.className = 'topbar';
      el.innerHTML = `<div class="in">
        <a class="brand" href="index.html"><span class="mark"><i></i></span><span data-i18n="brand"></span></a>
        <nav class="tabs">${links.map(([h, k]) => `<a href="${h}" class="${h === active ? 'on' : ''}" data-i18n="${k}"></a>`).join('')}</nav>
        <div class="tools"><button class="theme" id="langBtn" data-i18n="lang_other"></button>
        <button class="theme" id="themeBtn"></button></div></div>`;
      document.body.prepend(el);
      document.getElementById('themeBtn').onclick = () => {
        const next = DMS.isDark() ? 'light' : 'dark';
        document.documentElement.dataset.theme = next; store('dms01-theme', next);
        DMS.themeBtn();
        window.dispatchEvent(new Event('dms-theme'));
      };
      DMS.themeBtn();
      document.getElementById('langBtn').onclick = () => DMS.setLang(lang === 'fa' ? 'en' : 'fa');
      DMS.applyI18n();
    },
  };
  // translate the whole page once it is parsed (nav() runs before the body content exists)
  document.addEventListener('DOMContentLoaded', () => DMS.applyI18n());
})();
