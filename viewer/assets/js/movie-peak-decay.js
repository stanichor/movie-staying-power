(() => {
  'use strict';
  const image = document.querySelector('.post-content img[src$="/movie-staying-power/peak_decay.png"]');
  const expand = image?.closest('a');
  const chart = expand?.closest('p');
  const read = id => JSON.parse(document.getElementById(id)?.textContent || 'null');
  const models = read('movie-peak-decay');
  const rates = read('movie-decay-by-year');
  const ranks = read('movie-peak-rank');
  if (!chart || !models || !rates || !ranks || !window.ResizeObserver) return;

  // Match the two preceding charts by film title and year, independent of sort order.
  const peaks = new Map(ranks);
  const movies = rates.movies.map(([name,year,rate,power_exponent]) =>
    ({name,rate,power_exponent,peak:peaks.get(name)}));
  if (movies.length !== peaks.size || movies.some(d => !d.peak)) return;
  const ranked = [...movies].sort((a,b) => a.peak-b.peak);
  const xmax = Math.log2(ranked.at(-1).peak);
  const node = (tag, cls, text = '') => {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  };
  const span = (cls,text) => node('span',cls,text);
  const title = span('relevance-title','Do movies with bigger peaks fade faster?');
  const download = node('a','relevance-download');
  download.href = image.src;
  download.download = 'peak_decay.png';
  download.title = 'Download chart as PNG';
  download.setAttribute('aria-label',download.title);
  download.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
  title.append(download);
  const note = span('relevance-note','Each dot is a movie. Higher values on either vertical axis mean faster decay.');
  const panels = span('hype-panels');
  const axis = 'Peak weekly search interest relative to Despicable Me 3 →';
  const controls = span('population-controls');
  const select = node('select','');
  select.setAttribute('aria-label','Find a movie in both decay plots');
  select.add(new Option('Find a movie…',''));
  for (const d of movies) select.add(new Option(d.name,d.name));
  const details = span('population-details');
  details.setAttribute('aria-live','polite');
  controls.append(select,details);
  const credit = span('figure-credit');
  credit.append(span('','Google Trends · U.S. web searches · '+movies.length+' movies released from 2004 to 2024'),
    node('strong','','stanichor.net · Dec 2026'));

  const width = 360, bottom = 216;
  const X = t => 34 + 303*(t+.08)/7.16;
  const Y = v => bottom - 206*v/1.2;
  const px = d => X(Math.log2(d.peak));
  const fmt = n => n.toFixed(2).replace('-','−');
  const value = d => 'Peak '+(d.peak===1?'1':d.peak.toFixed(1))+'×  ·  k = '+d.power_exponent.toFixed(3)+'  ·  λ = '+d.rate.toFixed(3);
  const plots = [];
  let selected, hovered, tracking;
  function panel(key, name, label) {
    const model = models[key];
    const c = model.posterior_correlation;
    const summary = 'Posterior r = '+fmt(c.median)+'    90% CrI ['+fmt(c.lower_90)+', '+fmt(c.upper_90)+']';
    const section = span('hype-panel');
    const stage = span('population-stage');
    const tip = span('population-tip');
    tip.setAttribute('aria-hidden','true');
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 360 248');
    svg.setAttribute('role','img');
    svg.setAttribute('aria-label',name+' by log peak interest. '+summary.replace('CrI','credible interval'));
    const add = (tag,attrs) => {
      const el = document.createElementNS(svg.namespaceURI,tag);
      for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
      svg.append(el);
      return el;
    };
    const line = (x1,y1,x2,y2,stroke='#dfe8f1') => add('line',{x1,y1,x2,y2,stroke});
    const tick = (x,y,text,anchor='middle') => {
      add('text',{x,y,fill:'#506981','text-anchor':anchor,'font-size':12,'dominant-baseline':'central'}).textContent=text;
    };
    for (let i=0;i<=7;i++) {
      line(X(i),10,X(i),bottom+4);
      tick(X(i),bottom+18,(2**i)+'×');
    }
    for (let i=0;i<=6;i++) {
      line(30,Y(i/5),341,Y(i/5),i?'#dfe8f1':'#acc2d3');
      tick(24,Y(i/5),i?(i/5).toFixed(1):'0','end');
    }

    // Match the centered regression and HC3 confidence band on the PNG.
    const [[a,b],[,d]] = model.covariance;
    const point = (t,sign) => {
      const u = t-model.center;
      const half = model.critical*Math.sqrt(a+2*b*u+d*u*u);
      return X(t)+','+Y(model.intercept+u*model.slope+sign*half);
    };
    const edge = sign => Array.from({length:100},(_,i)=>point(xmax*i/99,sign));
    add('polygon',{fill:'#d8e7fb',points:edge(1).concat(edge(-1).reverse()).join(' ')});
    for (const film of ranked) {
      add('circle',{cx:px(film),cy:Y(film[key]),r:3.15,fill:'#668dad',opacity:.57,
        stroke:'white','stroke-width':.55,'data-film':film.name});
    }
    add('polyline',{points:point(0,0)+' '+point(xmax,0),stroke:'#205fc6','stroke-width':2.85,'pointer-events':'none'});
    const marker = add('circle',{r:5.7,fill:'#102e48',stroke:'white','stroke-width':1.6,'pointer-events':'none'});
    stage.append(svg,tip);
    section.append(node('strong','',name),span('pair-label',label),stage,
      span('pair-mobile-axis','Peak relative to Despicable Me 3 →'));
    panels.append(section);
    const stat = span('pair-stat',summary);
    panels.append(stat);
    const plot = {stage,svg,marker,tip,key};
    plots.push(plot);
    function nearest(event) {
      const box = svg.getBoundingClientRect();
      const scale = box.width/width;
      let best = event.pointerType==='touch'?24:13, match;
      for (const film of ranked) {
        const distance = Math.hypot(event.clientX-box.left-px(film)*scale,event.clientY-box.top-Y(film[key])*scale);
        if (distance<best) { best=distance; match=film; }
      }
      return match;
    }
    stage.onpointermove = e => {
      if (e.pointerType==='touch') return;
      const film = nearest(e);
      if (hovered!==film) { hovered=film; tracking=plot; render(); }
    };
    stage.onpointerleave = () => { hovered=null; render(); };
    stage.onclick = e => {
      const film = nearest(e);
      if (film || selected) choose(film===selected?null:film,plot);
      else expand.click();
    };
  }
  panel('power_exponent','Sustained attention','Power-law exponent (k) ↑');
  panel('rate','Hype','Exponential rate (λ per week) ↑');
  panels.append(span('pair-axis',axis));
  const legend = span('hype-caption');
  legend.append(span('hype-key','Linear fit and 90% confidence band'));
  function render() {
    const film = hovered || selected;
    for (const plot of plots) {
      const {marker,svg,tip,key} = plot;
      marker.setAttribute('visibility',film?'visible':'hidden');
      tip.hidden = !film || tracking!==plot;
      if (!film) continue;
      marker.setAttribute('cx',px(film));
      marker.setAttribute('cy',Y(film[key]));
      if (tip.hidden) continue;
      tip.replaceChildren(node('strong','',film.name),span('',value(film)));
      const factor = svg.clientWidth/width;
      const x = px(film)*factor, y = Y(film[key])*factor;
      tip.style.left = Math.max(0,Math.min(svg.clientWidth-tip.offsetWidth,x-tip.offsetWidth/2))+'px';
      tip.style.top = (y>tip.offsetHeight+14 ? y-tip.offsetHeight-12 : y+12)+'px';
    }
  }
  function choose(film,plot) {
    selected=film;
    hovered=null;
    tracking=plot;
    select.value=film?.name || '';
    details.textContent=film?value(film):'Select a movie to highlight it in both plots.';
    render();
  }
  select.onchange = () => choose(movies.find(d=>d.name===select.value));
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape' && !document.querySelector('dialog[open]')) choose(null);
  });
  document.addEventListener('pointerdown',e=>{
    if (!chart.contains(e.target) && (hovered || selected)) choose(null);
  });
  image.loading = 'eager';
  chart.append(title,note,panels,legend,controls,credit);
  chart.classList.add('relevance-plot','movie-year-chart','movie-peak-decay');
  choose(null);
  new ResizeObserver(render).observe(chart);
})();
