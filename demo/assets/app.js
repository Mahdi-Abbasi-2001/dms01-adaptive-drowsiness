// Shared helpers for the DMS-01 web app: navigation, theme toggle, Plotly styling.
(function () {
  const KEY = 'dms01-theme';
  function stored() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function store(v) { try { localStorage.setItem(KEY, v); } catch (e) {} }
  const t = stored();
  if (t) document.documentElement.dataset.theme = t;

  window.DMS = {
    css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); },
    isDark() {
      const t = document.documentElement.dataset.theme;
      return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    },
    STATE: {0: 'OK', 1: 'UNCERTAIN', 2: 'CHECK DRIVER', 3: 'DROWSINESS ALARM'},
    STATUS: {0: 'ACTIVE', 1: 'LIMITED', 2: 'FROZEN', 3: 'RESET', 4: 'OFF'},
    stateColor(s) { return DMS.css(['--ok', '--unc', '--check', '--alarm'][s] || '--unc'); },
    plotLayout(extra) {
      const fg = DMS.css('--ink'), grid = DMS.css('--rule'), mono = DMS.css('--mono');
      return Object.assign({
        paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
        font: {color: fg, size: 11, family: DMS.css('--sans')}, margin: {l: 54, r: 12, t: 8, b: 36},
        legend: {orientation: 'h', y: -0.12, font: {size: 11}}, hoverlabel: {font: {family: mono}},
        _grid: grid,
      }, extra || {});
    },
    nav(active) {
      const links = [['index.html', 'Overview'], ['replay.html', 'Dataset replay'], ['live.html', 'Live test']];
      const el = document.createElement('header');
      el.className = 'topbar';
      el.innerHTML = `<div class="in">
        <a class="brand" href="index.html"><span class="mark"><i></i></span>Adaptive Drowsiness Monitor</a>
        <nav class="tabs">${links.map(([h, l]) => `<a href="${h}" class="${h === active ? 'on' : ''}">${l}</a>`).join('')}</nav>
        <button class="theme" id="themeBtn" title="Switch light / dark">◐ theme</button></div>`;
      document.body.prepend(el);
      document.getElementById('themeBtn').onclick = () => {
        const next = DMS.isDark() ? 'light' : 'dark';
        document.documentElement.dataset.theme = next; store(next);
        window.dispatchEvent(new Event('dms-theme'));
      };
    },
  };
})();
