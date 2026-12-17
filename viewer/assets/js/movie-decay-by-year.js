(() => {
  'use strict';
  const source = document.getElementById('movie-decay-by-year');
  if (!source || !window.ResizeObserver) return;
  const payload = JSON.parse(source.textContent);
  for (const key of ['rate','power_exponent']) {
    draw(key, payload[key], payload.movies);
  }

  function draw(key, data, rows) {
    const power = key === 'power_exponent';
    const filename = power ? 'k_by_year.png' : 'lambda_by_year.png';
    const image = document.querySelector('.post-content img[src$="/movie-staying-power/'+filename+'"]');
    const expand = image?.closest('a');
    const chart = expand?.closest('p');
    if (!chart || !data) return;
    const movies = rows.map(([name,year,lambda,k]) => ({name,year,rate:power ? k : lambda}));
    const last = power ? 10 : 6;
    const metric = power ? 'k' : 'λ';
    const summary = power ? 'Time to 25%' : 'Half-life';
    const predict = year => data.intercept + (year - data.center) * data.slope;
    const threshold = power ? .25 : .5;
    const timeToThreshold = rate => power ? 4 ** (1 / rate) - 1 : Math.LN2 / rate;
    const decay = (rate, t) => power ? (1 + t) ** -rate : Math.exp(-rate * t);
    const interval = year => {
      const x = year - data.center;
      const [[a,b],[,c]] = data.covariance;
      return data.critical * Math.sqrt(a + 2*b*x + c*x*x);
    };
    const ink = '#102e48', muted = '#506981', grid = '#e0e9f1', blue = '#225fc5';
    const fits = [{year:2004, color:'#df4818'}, {year:2024, color:'#008878'}];
    const number = v => v.toFixed(3).replace('-', '−');
    const measure = v => timeToThreshold(v).toFixed(2)+' weeks';
    const node = (tag, cls, text = '') => {
      const el = document.createElement(tag);
      el.className = cls;
      el.textContent = text;
      return el;
    };
    function add(parent, tag, attrs) {
      const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
      for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
      parent.append(el);
      return el;
    }
    const line = (el,x1,y1,x2,y2,stroke=grid,extra={}) =>
      add(el,'line',{x1,y1,x2,y2,stroke,...extra});
    const label = (el,text,x,y,anchor='middle',fill=muted,size=12.5) => {
      const out = add(el,'text',{x,y,fill,'font-size':size,'text-anchor':anchor,'dominant-baseline':'central'});
      out.textContent = text;
      return out;
    };
    const dot = (el,cx,cy,r,fill,extra={}) =>
      add(el,'circle',{cx,cy,r,fill,stroke:'white','stroke-width':1,...extra});
    const samples = (max,n,fn) => Array.from({length:n+1},(_,i) => fn(i*max/n));

    const title = node('span','relevance-title',power ? 'Sustained attention fades faster for newer movies' : 'The half-life of movie hype nearly doubled');
    const download = node('a','relevance-download');
    download.href = image.src;
    download.download = filename;
    download.title = 'Download chart as PNG';
    download.setAttribute('aria-label',download.title);
    download.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
    title.append(download);
    const note = node('span','relevance-note',
      power ? 'The fitted power-law exponent rose from '+number(predict(2004))+' in 2004 to '+number(predict(2024))+' in 2024.' :
      'The curves show how hype fades at the fitted rates for 2004 (λ = ' + number(predict(2004)) +
      ') and 2024 (λ = ' + number(predict(2024)) + ').');
    const panels = node('span','hype-panels');
    const bottom = 237, top = 10, width = 370;
    function panel(heading, axis, description) {
      const section = node('span','hype-panel');
      const stage = node('span','population-stage');
      const svg = add(stage,'svg',{viewBox:'0 0 370 295',role:'img','aria-label':description});
      const caption = node('span','hype-caption');
      const tip = node('span','population-tip');
      tip.hidden = true;
      tip.setAttribute('aria-hidden','true');
      stage.append(tip);
      section.append(node('strong','',heading),stage,caption);
      panels.append(section);
      label(svg,axis,195,282,'middle',ink,14.5).setAttribute('font-weight',700);
      return {stage,svg,tip,caption};
    }
    const scatter = panel(power ? 'Power-law exponent (k) ↑' : 'Decay rate (λ per week) ↑','U.S. wide release year →',image.alt);
    const curves = panel(power ? 'Sustained attention remaining ↑' : 'Share of initial hype remaining ↑','Weeks since peak →',
      power ? 'Power-law decay of sustained attention at each fitted exponent.' : 'Exponential decay of transient attention at each fitted rate.');
    const sx = year => 44 + (year-2004)*15.35;
    const sy = rate => bottom - (bottom-top) * (power ? rate-.2 : rate/1.2);
    const tx = week => 48 + 270*week/last;
    const ty = share => bottom - (bottom-top)*share;
    function axes(svg,left,right,x,y,xTicks,yTicks,fmt) {
      for (const v of xTicks) {
        line(svg,x(v),top,x(v),bottom+4);
        label(svg,v,x(v),bottom+17);
      }
      for (const v of yTicks) {
        line(svg,left-4,y(v),right,y(v),v ? grid : '#afc0cf');
        label(svg,fmt(v),left-10,y(v),'end');
      }
    }
    axes(scatter.svg,36,360,sx,sy,[2004,2009,2014,2019,2024],power ? [.2,.4,.6,.8,1,1.2] : [0,.2,.4,.6,.8,1,1.2],String);
    axes(curves.svg,48,361,tx,ty,samples(last,power ? 5 : last,t=>t),[0,.25,.5,.75,1],v => 100*v+'%');
    const edge = sign => samples(20,100,i => {
      const y = i+2004;
      return [sx(y),sy(predict(y)+sign*interval(y))];
    });
    add(scatter.svg,'polygon',{points:edge(1).concat(edge(-1).reverse()).join(' '),fill:'#d8e7fb'});
    const dots = add(scatter.svg,'g',{});
    for (const d of movies) {
      dot(dots,sx(d.year),sy(d.rate),3.7,'#7392ac',{opacity:.65,'data-film':d.name,'stroke-width':.7});
    }
    line(scatter.svg,sx(2004),sy(predict(2004)),sx(2024),sy(predict(2024)),blue,{'stroke-width':2.5});
    scatter.caption.append(node('span','hype-key','Linear fit and 90% confidence band'));
    line(curves.svg,48,ty(threshold),power ? tx(last) : 361,ty(threshold),'#91a9bd',{'stroke-dasharray':'5 4'});
    const path = rate => 'M'+samples(last,150,t => [tx(t),ty(decay(rate,t))]).join(' L');
    curves.caption.append(node('strong','',summary));
    for (const {year,color} of fits) {
      const rate = predict(year);
      add(curves.svg,'path',{d:path(rate),stroke:color,'stroke-width':3.2,fill:'none'});
      const x = tx(timeToThreshold(rate));
      line(curves.svg,x,ty(threshold),x,bottom,color,{'stroke-dasharray':'4 3'});
      dot(curves.svg,x,ty(threshold),5,color);
      label(curves.svg,year,tx(last)+7,ty(decay(rate,last)),'start',color,14).setAttribute('font-weight',700);
      const key = node('strong','',measure(rate));
      key.style.color = color;
      key.setAttribute('aria-label',year+' '+summary+' '+key.textContent);
      curves.caption.append(key);
    }
    const highlight = dot(scatter.svg,0,0,5.7,blue,{'stroke-width':2,'pointer-events':'none'});
    const filmCurve = add(curves.svg,'path',{stroke:blue,'stroke-width':2.6,fill:'none','stroke-dasharray':'6 3'});
    const cursor = add(curves.svg,'g',{'pointer-events':'none'});
    const stats = node('span','hype-stats');
    stats.append(node('span','','Annual slope  '+number(data.slope)+'   (90% CI  '+data.interval.map(number).join(' to ')+')'),
      node('span','',power ? 'Positive slope in '+data.direction.positive_draws.toLocaleString('en-US')+
        ' of '+data.direction.joint_draws.toLocaleString('en-US')+' posterior draws' :
        'Posterior P(negative slope)  '+(data.direction.probability_negative*100).toFixed(3)+'%'));
    const controls = node('span','population-controls');
    const select = node('select','');
    select.setAttribute('aria-label','Find a movie by '+(power ? 'sustained attention' : 'hype'));
    select.add(new Option('Find a movie…',''));
    for (const d of movies) select.add(new Option(d.name,d.name));
    const details = node('span','population-details');
    details.setAttribute('aria-live','polite');
    controls.append(select,details);
    const credit = node('span','figure-credit');
    credit.append(node('span','','Google Trends · '+movies.length+' movies released in the U.S. from 2004 to 2024'),
      node('strong','','stanichor.net · Dec 2026'));

    let selected, hovered, week = 2, tracking = false;
    function tooltip({svg,tip}, x, y, heading, rows) {
      tip.replaceChildren(node('strong','',heading));
      for (const [key,value] of rows) {
        const row = node('span','',key);
        row.append(node('b','',value));
        tip.append(row);
      }
      tip.hidden = false;
      const scale = svg.clientWidth/width;
      const px = x*scale, py = y*scale;
      // Park the comparison on the opposite side of the week being inspected.
      const room = svg.clientWidth - tip.offsetWidth;
      const left = svg === curves.svg ? (px < svg.clientWidth/2 ? room : 0)
        : Math.max(0,Math.min(room,px-tip.offsetWidth/2));
      tip.style.left = left+'px';
      const above = py > tip.offsetHeight+13;
      const offset = svg === curves.svg ? (above ? 4 : svg.clientHeight-tip.offsetHeight-55)
        : (above ? py-tip.offsetHeight-13 : py+13);
      tip.style.top = Math.max(0,offset)+'px';
    }
    const current = () => hovered || selected;
    function inspect(show) {
      tracking = show;
      const d = current();
      const rows = fits.map(f => [String(f.year),predict(f.year),f.color]);
      if (d) rows.push([d.name,d.rate,blue]);
      const values = rows.map(([key,rate]) => [key,(decay(rate,week)*100).toFixed(1)+'%']);
      const title = 'Week '+Number(week.toFixed(1));
      curves.stage.setAttribute('aria-valuenow',week);
      curves.stage.setAttribute('aria-valuetext',title+'. '+values.map(v=>v.join(' ')).join(', '));
      cursor.replaceChildren();
      curves.tip.hidden = true;
      if (!show) return;
      line(cursor,tx(week),top,tx(week),bottom,muted,{'stroke-dasharray':'3 3'});
      for (const [,rate,c] of rows) dot(cursor,tx(week),ty(decay(rate,week)),4.5,c);
      tooltip(curves,tx(week),ty(decay(predict(2024),week)),title,values);
    }
    function render() {
      const d = current();
      dots.setAttribute('opacity',d ? .48 : 1);
      highlight.setAttribute('visibility',d ? 'visible' : 'hidden');
      filmCurve.setAttribute('d',d ? path(d.rate) : '');
      details.classList.toggle('active',!!d);
      details.replaceChildren();
      if (d) {
        if (hovered && hovered !== selected) details.append(node('span','',d.name+' · '));
        details.append(node('span','',metric+' = '+number(d.rate)+' · '),
          node('span','hype-duration',summary+' '+measure(d.rate)));
      } else {
        details.textContent = 'Select a movie to compare its curve with both years.';
      }
      scatter.tip.hidden = !hovered;
      if (d) {
        highlight.setAttribute('cx',sx(d.year));
        highlight.setAttribute('cy',sy(d.rate));
        if (hovered) tooltip(scatter,sx(d.year),sy(d.rate),d.name,[
          ['U.S. wide release',d.year],[power ? 'Exponent (k)' : 'Decay rate (λ)',number(d.rate)],[summary,measure(d.rate)]]);
      }
      inspect(tracking);
    }
    function choose(d) {
      selected = d;
      hovered = null;
      select.value = d?.name || '';
      tracking = false;
      render();
    }
    function hit(e) {
      const box = scatter.svg.getBoundingClientRect(), scale = box.width/width;
      let best = e.pointerType === 'touch' ? 18 : 10, nearest;
      for (const d of movies) {
        const distance = Math.hypot(e.clientX-box.left-sx(d.year)*scale,e.clientY-box.top-sy(d.rate)*scale);
        if (distance < best) { best=distance; nearest=d; }
      }
      return nearest;
    }
    select.onchange = () => choose(movies.find(d=>d.name===select.value));
    scatter.stage.onpointermove = e => {
      if (e.pointerType === 'touch') return;
      const d = hit(e);
      if (hovered !== d) { hovered = d; render(); }
    };
    scatter.stage.onpointerleave = () => { hovered = null; render(); };
    scatter.stage.onclick = e => {
      const d = hit(e);
      if (!d && !selected) return expand.click();
      choose(d === selected ? null : d);
      if (selected && e.pointerType === 'touch') {
        hovered = selected;
        render();
      }
    };
    const slider = curves.stage;
    slider.tabIndex = 0;
    slider.setAttribute('role','slider');
    slider.setAttribute('aria-label','Weeks since peak. Use arrow keys to compare remaining hype.');
    slider.setAttribute('aria-valuemin','0');
    slider.setAttribute('aria-valuemax',String(last));
    function move(v) {
      week = Math.min(last,Math.max(0,Math.round(v*10)/10));
      inspect(true);
    }
    function track(e) {
      const box = curves.svg.getBoundingClientRect();
      move(((e.clientX-box.left)*width/box.width-tx(0))*last/270);
    }
    slider.onpointermove = e => { if (e.pointerType !== 'touch') track(e); };
    slider.onclick = track;
    slider.onpointerleave = e => { if (e.pointerType !== 'touch') inspect(false); };
    slider.onfocus = () => { if (slider.matches(':focus-visible')) inspect(true); };
    slider.onblur = () => inspect(false);
    slider.onkeydown = e => {
      const keys = {ArrowLeft:week-.1,ArrowDown:week-.1,ArrowRight:week+.1,ArrowUp:week+.1,
        Home:0,End:last,PageUp:week+1,PageDown:week-1};
      if (!Object.hasOwn(keys,e.key)) return;
      e.preventDefault();
      move(keys[e.key]);
    };
    document.addEventListener('keydown',e => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) choose();
    });
    document.addEventListener('pointerdown',e => {
      if (!chart.contains(e.target) && (selected || hovered || tracking)) choose();
      else if (!scatter.stage.contains(e.target) && hovered) { hovered = null; render(); }
    });
    // The site viewer reads the hidden image’s natural dimensions when opened.
    image.removeAttribute('srcset');
    image.loading = 'eager';
    expand.setAttribute('aria-label',power ? 'Open full-size sustained attention chart' : 'Open full-size movie hype chart');
    chart.append(title,note,panels,stats,controls,credit);
    chart.classList.add('relevance-plot','movie-year-chart',power ? 'movie-k' : 'movie-hype');
    new ResizeObserver(render).observe(scatter.stage);
    render();
  }
})();
