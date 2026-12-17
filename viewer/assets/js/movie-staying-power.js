/* Saved posterior curves for the movie staying-power appendix. No dependencies. */
(() => {
  'use strict';
  const COLORS = ['#205fc7', '#c74917'];
  const NS = 'http://www.w3.org/2000/svg';


  function validateMovie(data, entry) {
    if (data.version !== 2 || data.id !== entry.id || data.title !== entry.title
        || data.peak_date !== entry.peak_date || data.first_week !== entry.first_week) {
      throw new Error('The movie data do not match the catalog.');
    }
    const count = entry.last_week - entry.first_week + 1;
    for (const key of ['observed', 'exponential', 'power_law', 'total', 'lower_90', 'upper_90']) {
      if (!Array.isArray(data[key]) || data[key].length !== count
          || data[key].some(value => !(key === 'observed' && value === null)
            && (!Number.isFinite(value) || value < 0 || (key === 'observed' && value === 0)))) {
        throw new Error('The weekly curve data are incomplete.');
      }
    }
    if (data.total.some((value, i) => data.lower_90[i] <= 0 || value <= 0
        || data.lower_90[i] > value || value > data.upper_90[i])) throw new Error('Invalid credible interval.');
    for (const key of ['rate', 'power_exponent', 'weight', 'half_life']) {
      const p = data.parameters?.[key];
      if (!p || ![p.lower_90, p.median, p.upper_90].every(v => Number.isFinite(v) && v > 0)
          || p.lower_90 > p.median || p.median > p.upper_90 || (key === 'weight' && p.upper_90 >= 1)) {
        throw new Error('Invalid parameter summary.');
      }
    }
    if (!Number.isFinite(entry.peak) || entry.peak <= 0) throw new Error('Invalid linked peak.');
    return data;
  }

  function makeSeries(data, entry, shared) {
    const multiplier = shared ? entry.peak / 100 : 1;
    return {
      id: entry.id, title: entry.title, first: data.first_week, last: entry.last_week,
      peakDate: entry.peak_date, parameters: data.parameters,
      points: data.exponential.map((value, index) => {
        const exponential = value * multiplier;
        const power = data.power_law[index] * multiplier;
        return { week: data.first_week + index,
          observed: data.observed[index] === null ? null : data.observed[index] * multiplier,
          exponential, power, total: data.total[index] * multiplier,
          lower: data.lower_90[index] * multiplier, upper: data.upper_90[index] * multiplier };
      }),
    };
  }

  function niceStep(span, target) {
    const rough = span / Math.max(1, target);
    const power = 10 ** Math.floor(Math.log10(rough || 1));
    const fraction = rough / power;
    return [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => fraction <= n) * power;
  }

  function domain(series, logarithmic, observed, width, interval = false, end = Math.max(...series.map(film => film.last), 1)) {
    const values = [];
    for (const film of series) for (const p of film.points) {
      // Tiny exponential tails must not stretch the log axis by hundreds of orders.
      if (p.total > 0) values.push(p.total);
      if (interval) values.push(p.lower, p.upper);
      if (observed && p.observed !== null && p.observed > 0) values.push(p.observed);
    }
    let low = Math.min(...values), high = Math.max(...values);
    let yTicks;
    if (logarithmic) {
      const a = Math.min(-1, Math.floor(Math.log10(low))), b = Math.max(a + 1, Math.ceil(Math.log10(high)));
      low = 10 ** a; high = 10 ** b;
      const stride = Math.max(1, Math.ceil((b - a) / 6));
      yTicks = [];
      for (let power = a; power <= b; power += stride) yTicks.push(10 ** power);
      if (yTicks[yTicks.length - 1] !== high) yTicks.push(high);
    } else {
      const step = niceStep(high, 5);
      low = 0; high = Math.ceil(high / step) * step;
      yTicks = [];
      for (let value = 0; value <= high + step / 100; value += step) yTicks.push(value);
    }
    const count = width < 460 ? 4 : 8;
    const xTicks = Array.from({length:count+1}, (_,i)=>Math.round(i*end/count));
    return { x: [0, end], y: [low, high], xTicks, yTicks };
  }

  function linePath(points, field, x, y, logarithmic) {
    let penDown = false;
    return points.map(point => {
      const value = point[field];
      if (value === null || !Number.isFinite(value) || (logarithmic && value <= 0)) {
        penDown = false;
        return '';
      }
      const command = penDown ? 'L' : 'M'; penDown = true;
      // Keep values far outside the visible log range numerically manageable.
      return `${command}${x(point.week).toFixed(2)},${Math.max(-10000, Math.min(10000, y(value))).toFixed(2)}`;
    }).join('');
  }

  function format(value) {
    if (value === null) return 'Not reported';
    return new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
  }

  function formatTick(value) {
    if (value > 0 && value < .01) return value.toExponential(0);
    return new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }).format(value);
  }

  function bandPath(points, x, y, logarithmic) {
    return linePath(points, 'upper', x, y, logarithmic)
      + linePath([...points].reverse(), 'lower', x, y, logarithmic).replace(/^M/, 'L') + 'Z';
  }

  const api = { validateMovie, makeSeries, niceStep, domain, linePath, bandPath, format, formatTick };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof document === 'undefined') return;

  function svgNode(tag, attributes = {}, text) {
    const element = document.createElementNS(NS, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  async function mount(root, instance) {
    const get = name => root.querySelector(`[data-role="${name}"]`);
    const controls = get('controls'), first = get('movie'), second = get('compare');
    const chart = get('chart'), legend = get('legend'), time = get('time'), limit = get('limit');
    const parameters = get('parameters'), stats = get('stats'), results = get('results');
    const status = get('status'), retry = get('retry'), fallback = get('fallback'), note = get('note');
    const switches = {layout:'combined', scale:'linear', units:'own'};
    const expanded = {combined:true, components:false};
    const films = [...root.querySelectorAll('.curve-film')];
    const hiddenMovies = new Set();
    const enabled = new Set(['total']);
    const labels = {total:'Total fit', exponential:'Hype', power:'Sustained', observed:'Weekly data', interval:'90% band'};
    const headings = {total:'Total interest', exponential:'Transient attention', power:'Sustained attention'};
    const kinds = ['exponential','power','total'];
    let catalog, version = 0, active = [], plots = [], visible = [];
    const cache = new Map();
    const catalogUrl = new URL(root.dataset.src, document.baseURI);
    const read = async url => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    };

    function message(text, error = false) {
      status.textContent = text; status.hidden = !text;
      retry.hidden = !error;
    }

    function film(entry) {
      if (!cache.has(entry.id)) {
        const url = new URL(entry.file, catalogUrl); url.searchParams.set('v', catalog.version);
        const request = read(url).then(data => validateMovie(data, entry))
          .catch(error => { cache.delete(entry.id); throw error; });
        cache.set(entry.id, request);
      }
      return cache.get(entry.id);
    }


    const parameterFields = [
      ['half_life', 'Hype half-life'], ['rate', 'Rate (λ)'],
      ['power_exponent', 'Exponent (k)'], ['weight', 'Initial hype (w)']
    ];

    function parameterTable(stacked) {
      const table = element('table');
      const header = table.createTHead().insertRow(), body = table.createTBody();
      function heading(row, title, color) {
        const th = element('th', '', title);
        th.scope = row === header ? 'col' : 'row';
        if (color) th.style.color = color;
        row.append(th);
      }
      function value(row, movie, key) {
        const p = movie.parameters[key];
        const cell = row.insertCell();
        cell.textContent = format(p.median) + (key === 'half_life' ? ' wk' : '');
        cell.append(element('small', '', format(p.lower_90) + '–' + format(p.upper_90)));
      }
      if (stacked) {
        heading(header, 'Parameter');
        for (const movie of visible) heading(header, movie.title, movie.color);
        for (const [key, name] of parameterFields) {
          const row = body.insertRow();
          heading(row, name);
          for (const movie of visible) value(row, movie, key);
        }
      } else {
        heading(header, 'Movie');
        for (const [, name] of parameterFields) heading(header, name);
        for (const movie of visible) {
          const row = body.insertRow();
          heading(row, movie.title, movie.color);
          for (const [key] of parameterFields) value(row, movie, key);
        }
      }
      parameters.replaceChildren(table);
    }

    function plot(panel, keys, bounds, height) {
      const width = Math.max(180, panel.clientWidth);
      const log = switches.scale === 'log';
      const [low, high] = bounds.y;
      const left = 12 + Math.max(3, ...bounds.yTicks.map(v => formatTick(v).length)) * 8;
      const right = width - 14, top = 10, bottom = height - 29;
      const x = week => left + week * (right - left) / bounds.x[1];
      const y = value => bottom - (bottom - top) * (log ? Math.log(value / low) / Math.log(high / low) : value / high);
      const id = 'movie-clip-' + instance + '-' + plots.length;
      const svg = svgNode('svg', {viewBox:'0 0 ' + width + ' ' + height, role:'img',
        'aria-label':panel.textContent + ' by week since peak for ' + visible.map(m=>m.title).join(' and ')});
      const text = {fill:'#506980', 'font-size':width < 310 ? 12 : 13, 'font-weight':450};
      for (const t of bounds.xTicks) {
        svg.append(svgNode('line',{x1:x(t), x2:x(t), y1:top, y2:bottom+4, stroke:'#dbe6ef'}),
          svgNode('text',{...text, x:x(t), y:bottom+21, 'text-anchor':'middle'}, t));
      }
      for (const v of bounds.yTicks) {
        svg.append(svgNode('line',{x1:left-4, x2:right, y1:y(v), y2:y(v), stroke:v===low?'#a3bbcf':'#dbe6ef'}),
          svgNode('text',{...text, x:left-7, y:y(v)+4, 'text-anchor':'end'}, formatTick(v)));
      }
      const clip = svgNode('clipPath', {id});
      clip.append(svgNode('rect',{x:left-3, y:top-3, width:right-left+6, height:bottom-top+3}));
      const layer = svgNode('g',{'clip-path':'url(#'+id+')'});
      const markers = svgNode('g');
      svg.append(clip, layer, markers);
      if (keys.includes('total')) {
        for (const {points,color} of visible) {
          if (enabled.has('interval')) layer.append(svgNode('path',
            {d:bandPath(points,x,y,log),fill:color,opacity:.14,'data-series':'interval'}));
          if (enabled.has('observed')) {
            const dots = svgNode('g', {fill:color,opacity:.52,'data-series':'observed'});
            for (const p of points) if (p.observed !== null) {
              dots.append(svgNode('circle',{cx:x(p.week),cy:y(p.observed),r:2.6}));
            }
            layer.append(dots);
          }
        }
      }
      for (const key of keys) for (const {points,color} of visible) {
        const solid = key === 'total' || switches.layout === 'components';
        layer.append(svgNode('path', {d:linePath(points,key,x,y,log), fill:'none', stroke:color,
          'stroke-linejoin':'round','stroke-width':solid?3:2.1,'data-series':key,
          'stroke-dasharray':solid?'none':key==='exponential'?'6 4':'2.5 3'}));
      }
      const numbers = element('div','curve-numbers');
      panel.append(svg);
      if (switches.layout === 'components') panel.append(numbers);
      plots.push({keys, markers, numbers, x, y, low, top, bottom});
    }

    // Move the guides without rebuilding paths or changing the selected week on hover.
    function readWeek() {
      if (!visible.length) return;
      const week = Number(time.value);
      const title = 'Week ' + week;
      get('week').textContent = title;
      const point = movie => movie.points[week - movie.first];
      const cell = (movie, key) => point(movie) ? format(point(movie)[key]) : '—';
      const keys = plots.flatMap(p => p.keys).reverse();
      if (enabled.has('observed')) keys.push('observed');
      time.setAttribute('aria-valuetext', title + '. ' + visible.map(movie =>
        movie.title + ' ' + keys.map(key => labels[key] + ' ' + cell(movie,key)).join(', ')).join('. '));
      for (const plot of plots) {
        const {markers, numbers, x, y, low, top, bottom} = plot;
        markers.replaceChildren(svgNode('line', {x1:x(week), x2:x(week), y1:top, y2:bottom,
          stroke:'#7892aa','stroke-width':1.2,'stroke-dasharray':'4 3'}));
        numbers.replaceChildren();
        for (const movie of visible) {
          for (const key of plot.keys) {
            const v = point(movie)?.[key];
            if (v >= low) markers.append(svgNode('circle',{cx:x(week),cy:y(v),r:plot.keys.length===1||key==='total'?5:3.8,
              stroke:'white','stroke-width':1.4,fill:movie.color}));
          }
          if (switches.layout === 'components') {
            const value = element('strong','',cell(movie,plot.keys[0]));
            value.style.color = movie.color;
            value.setAttribute('aria-label',movie.title + ' ' + value.textContent);
            numbers.append(value);
          }
        }
      }
      if (switches.layout !== 'combined') return;
      const readout = chart.querySelector('.curve-read');
      readout.replaceChildren(element('strong','',title));
      for (const movie of visible) {
        const block = element('div');
        block.style.color = movie.color;
        const date = new Date(movie.peakDate+'T00:00:00Z').toLocaleDateString('en-US',
          {month:'short',day:'numeric',year:'numeric',timeZone:'UTC'});
        block.append(element('strong','',movie.title),element('small','','Peak week · '+date),
          element('span','curve-value',cell(movie,keys[0])));
        if (enabled.has('interval') && point(movie)) {
          block.append(element('small','','90% CrI  '+cell(movie,'lower')+'–'+cell(movie,'upper')));
        }
        for (const key of keys.slice(1)) {
          const row = element('div');
          row.append(element('span','',labels[key]),element('b','',cell(movie,key)));
          block.append(row);
        }
        readout.append(block);
      }
    }

    function draw() {
      if (!active.length) return;
      const separate = switches.layout === 'components', shared = switches.units === 'shared';
      const start = Math.max(...active.map(([m])=>m.first_week));
      const longest = Math.max(...active.map(([m])=>m.last_week));
      for (const option of limit.options) option.disabled = Number(option.value) <= start;
      if (Number(limit.value) <= start) limit.value = '104';
      const end = limit.value === 'all' ? longest : Math.min(longest, Number(limit.value));
      time.max = end;
      time.min = Math.min(...active.map(([m])=>m.first_week));
      visible = [];
      films.forEach((button,i) => {
        const entry = active[i]?.[0];
        const shown = entry && !hiddenMovies.has(i);
        button.setAttribute('aria-pressed',String(!!shown));
        button.disabled = !entry || (shown && active.length-hiddenMovies.size === 1);
        button.title = entry ? entry.title : 'No comparison';
        button.setAttribute('aria-label','Show '+button.title);
        if (!shown) return;
        const movie = makeSeries(active[i][1],entry,shared);
        movie.color = COLORS[i];
        movie.points = movie.points.filter(p=>p.week<=end);
        visible.push(movie);
      });
      get('title').textContent = separate ? 'Hype, sustained attention and total interest' : 'How quickly does attention fade?';
      note.textContent = (shared ? 'Frozen (2013) sets the scale at 100.' : 'Each movie’s observed peak is 100.')
        + (separate ? ' The three panels use the same vertical scale.' : ' The fitted curves can start above or below it.');
      for (const m of visible) if (m.first) note.textContent += ' '+m.title+' begins at week '+m.first+'.';
      for (const button of legend.querySelectorAll('button')) {
        button.hidden = separate && kinds.includes(button.value);
        button.setAttribute('aria-pressed',enabled.has(button.value));
      }
      legend.lastElementChild.hidden = !separate;
      chart.classList.toggle('curve-separate',separate);
      const stacked = chart.getBoundingClientRect().width < 650;
      const groups = separate ? kinds.map(key=>[key]) : [kinds.filter(key=>enabled.has(key))];
      chart.replaceChildren();
      const panels = groups.map(keys => {
        const panel = element('div','curve-panel');
        panel.append(element('strong','',separate ? headings[keys[0]] : 'Interest remaining ↑'));
        chart.append(panel);
        return panel;
      });
      if (!separate) chart.append(element('div','curve-read'));
      // Retain the selected window when the longer movie is temporarily hidden.
      const bounds = domain(visible, switches.scale === 'log', enabled.has('observed'),
        panels[0].clientWidth, enabled.has('interval'), end);
      plots = [];
      panels.forEach((panel,i)=>plot(panel,groups[i],bounds,separate?(stacked?165:246):(stacked?235:294)));
      readWeek();
      parameterTable(stacked);
      window.chartData?.table(stats,'Weekly interest ('+(shared?'Frozen peak':'own peak')+' = 100)',
        ['Movie','Week','Total fit','Hype','Sustained','Lower 90%','Upper 90%','Weekly data'],
        ()=>visible.flatMap(m=>m.points.map(p=>[m.title,p.week,...[p.total,p.exponential,p.power,p.lower,p.upper,p.observed].map(format)])));
    }

    for (const key of Object.keys(switches)) {
      const buttons = get(key).querySelectorAll('button');
      for (const button of buttons) button.addEventListener('click',()=>{
        if (key === 'layout') {
          expanded[switches.layout] = stats.open;
          stats.open = expanded[button.value];
        }
        switches[key] = button.value;
        for (const b of buttons) b.setAttribute('aria-pressed',b===button);
        draw();
      });
    }
    for (const [key,label] of Object.entries(labels)) {
      const button = element('button');
      button.type = 'button';
      button.value = key;
      button.append(element('i'),label);
      button.addEventListener('click',()=>{
        if (enabled.has(key)) {
          if (kinds.includes(key) && kinds.filter(k=>enabled.has(k)).length === 1) return;
          enabled.delete(key);
          if (key === 'total') { enabled.delete('interval'); enabled.delete('observed'); }
        } else {
          enabled.add(key);
          if (!kinds.includes(key)) enabled.add('total');
        }
        draw();
      });
      legend.append(button);
    }
    legend.append(element('strong','','Interest remaining ↑'));
    films.forEach((button,i)=>button.addEventListener('click',()=>{
      if (hiddenMovies.has(i)) hiddenMovies.delete(i);
      else hiddenMovies.add(i);
      draw();
    }));
    time.addEventListener('input',readWeek);
    limit.addEventListener('change',draw);

    async function update() {
      const token = ++version;
      results.hidden = true; active = []; hiddenMovies.clear();
      const ids = [first.value, second.value].filter(Boolean);
      const entries = ids.map(id => catalog.movies.find(movie => movie.id === id));
      if (entries.some(entry => !entry)) return;
      for (const option of second.options) option.disabled = option.value === first.value;
      message('Loading movie curves…');
      try {
        const data = await Promise.all(entries.map(film));
        if (token !== version) return;
        active = entries.map((entry, i) => [entry, data[i]]);
        results.hidden = false; fallback.hidden = true; draw(); message('');
      } catch (error) {
        if (token === version) { active = []; results.hidden = true; message('Could not load these curves. Please try again.', true); }
      }
    }

    async function initialize() {
      message('Loading movie catalog…');
      try {
        catalog = await read(catalogUrl);
        if (catalog.version !== 2 || !Array.isArray(catalog.movies) || catalog.movies.length !== 206
            || new Set(catalog.movies.map(movie => movie.id)).size !== 206) throw new Error('Invalid catalog');
        first.replaceChildren(); second.replaceChildren(new Option('No comparison', ''));
        for (const movie of catalog.movies) {
          first.append(new Option(movie.title, movie.id)); second.append(new Option(movie.title, movie.id));
        }
        first.value = catalog.movies.find(movie => movie.title === 'Frozen (2013)')?.id || catalog.movies[0].id;
        second.value = catalog.movies.find(m=>m.title==='Frozen II (2019)')?.id || ''; controls.hidden = false;
        await update();
      } catch (error) { catalog = null; message('Could not load the movie catalog. Please try again.', true); }
    }
    first.addEventListener('change', () => { if (second.value === first.value) second.value = ''; update(); });
    second.addEventListener('change', update);
    retry.addEventListener('click', () => catalog ? update() : initialize());
    if (typeof ResizeObserver !== 'undefined') {
      let lastWidth = 0;
      new ResizeObserver(entries => {
        const width = Math.round(entries[0].contentRect.width);
        if (width && width !== lastWidth) { lastWidth = width; if (active.length) draw(); }
      }).observe(chart);
    } else {
      let redraw;
      window.addEventListener('resize', () => { clearTimeout(redraw); redraw = setTimeout(() => { if (active.length) draw(); }, 100); });
    }
    await initialize();
  }

  document.querySelectorAll('[data-movie-explorer]').forEach((root, index) => mount(root, index));
})();
