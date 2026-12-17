(() => {
  'use strict';
  const source = document.getElementById('movie-peak-rank');
  const image = document.querySelector('.post-content img[src$="/peak_rank_linear.png"]');
  const expand = image?.closest('a');
  const chart = expand?.closest('p');
  if (!source || !chart || !window.ResizeObserver) return;
  const movies = JSON.parse(source.textContent).map(([name, peak], i) => ({name, peak, rank:i+1}));
  const urls = [image.src, new URL(source.dataset.log, document.baseURI).href];
  const ink = '#102e48', muted = '#506981', blue = '#2462bc', teal = '#007f72', orange = '#cc4517';
  const amount = d => (d.rank === 1 ? '1' : d.peak.toFixed(1)) + '×';
  const rank = d => 'Rank ' + d.rank + ' of ' + movies.length;
  const create = (tag, cls, text = '') => {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  };
  const span = (cls, text) => create('span', cls, text);
  const title = span('relevance-title','Peak search interest, from Despicable Me 3 to Endgame');
  const download = create('a','relevance-download');
  download.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
  title.append(download);
  const note = span('relevance-note');
  const header = span('peak-header');
  const scale = span('peak-scale');
  scale.setAttribute('role','group');
  scale.setAttribute('aria-label','Peak interest scale');
  const buttons = ['Linear','Logarithmic'].map((name,i) => {
    const button = create('button','',name);
    button.type = 'button';
    button.onclick = () => {
      hovered = null;
      log = i === 1;
      draw();
    };
    scale.append(button);
    return button;
  });
  header.append(create('strong','','Peak search interest ↑'),scale);
  const stage = span('population-stage');
  stage.tabIndex = 0;
  stage.setAttribute('role','slider');
  stage.setAttribute('aria-label','Movie rank from lowest to highest peak. Use arrow keys to explore.');
  stage.setAttribute('aria-valuemin',1);
  stage.setAttribute('aria-valuemax',movies.length);
  const tip = span('population-tip');
  tip.hidden = true;
  tip.setAttribute('aria-hidden','true');
  const controls = span('population-controls');
  const select = create('select','');
  select.setAttribute('aria-label','Find a movie by peak search interest');
  select.add(new Option('Find a movie…',''));
  for (const d of [...movies].sort((a,b)=>a.name.localeCompare(b.name,'en'))) {
    select.add(new Option(d.name,d.name));
  }
  const details = span('population-details');
  details.setAttribute('aria-live','polite');
  controls.append(select,details);
  const credit = span('figure-credit');
  credit.append(span('','Google Trends · U.S. web searches · 206 movies released from 2004 to 2024'),
    create('strong','','stanichor.net · Dec 2026'));

  // Each layout keeps the same six reference films, even on small screens.
  // Coordinates are label anchors for wide linear, wide log, narrow linear and narrow log.
  const labels = [
    ['Despicable Me 3',orange,[ 61,232],[ 65,273],[ 49,254],[ 57,314]],
    ['Cars',ink,           [198,269],[164,148],[110,299],[110,183]],
    ['Toy Story 3',ink,    [353,206],[326,102],[183,207],[172,132]],
    ['Frozen',ink,         [480,160],[487, 63],[218,158],[221, 94]],
    ['Twilight',ink,       [584, 83],[607, 33],[277, 95],[272, 53]],
    ['Avengers: Endgame',teal,[652, 12],[674,12],[293, 16],[299, 13]]
  ];
  let log = false, narrow, svg, marker, hovered, selected, width;
  function draw() {
    narrow = stage.clientWidth < 590;
    width = narrow ? 360 : 744;
    const left = narrow ? 43 : 54, right = narrow ? 340 : 722;
    const bottom = narrow ? 366 : 326, height = bottom + 70;
    const x = i => left+(i-1)*(right-left)/(movies.length-1);
    const y = v => bottom-(bottom-(narrow?30:18))*(log ? Math.log2(v)/7 : v/104);
    function add(tag,attrs,parent) {
      const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
      for (const [key,val] of Object.entries(attrs)) el.setAttribute(key,val);
      if (parent) parent.append(el);
      return el;
    }
    svg = add('svg',{viewBox:'0 0 '+width+' '+height,'aria-hidden':'true'});
    const line = (x1,y1,x2,y2,stroke='#dfe8ef',parent=svg) =>
      add('line',{x1,y1,x2,y2,stroke},parent);
    const text = (value,x,y,anchor='middle',color=muted,bold=false,parent=svg) => {
      const el = add('text',{x,y,'text-anchor':anchor,'dominant-baseline':'central',fill:color,
        'font-size':narrow ? (bold?12:11.5) : (bold?14:13),'font-weight':bold ? 700 : 400},parent);
      el.textContent=value;
    };
    for (const value of (log ? [1,2,4,8,16,32,64,128] : [0,20,40,60,80,100])) {
      line(left-5,y(value),right+5,y(value));
      text(value+'×',left-10,y(value),'end');
    }
    for (const i of [1,50,100,150,movies.length]) {
      line(x(i),16,x(i),bottom+5);
      text(i,x(i),bottom+22);
    }
    text('Movie rank from lowest to highest peak →',(left+right)/2,bottom+53,'middle',ink,true);
    for (const d of movies) {
      d.x=x(d.rank);
      d.y=y(d.peak);
    }
    const points = movies.map(d=>d.x+','+d.y).join(' ');
    add('polygon',{points:left+','+bottom+' '+points+' '+right+','+bottom,fill:'#dceaf6',opacity:.55},svg);
    line(left-6,bottom,right+7,bottom,'#a8bdce');
    for (const d of movies) {
      add('circle',{cx:d.x,cy:d.y,r:narrow?1.9:2.6,fill:'#7199b9',stroke:'white',
        'stroke-width':narrow ? .25 : .45,'data-film':d.name},svg);
    }
    for (const [name,color,...positions] of labels) {
      const d=movies.find(m=>m.name.slice(0,-7)===name);
      const [tx,ty]=positions[(narrow?2:0)+Number(log)];
      const leftAligned = name==='Despicable Me 3' || (name==='Cars' && !log);
      const group=add('g',{'data-rank':d.rank},svg);
      line(tx,ty+9,d.x,d.y,color===ink?'#69869d':color,group);
      add('circle',{cx:d.x,cy:d.y,r:narrow?4.6:5.6,fill:color===ink?blue:color,
        stroke:'white','stroke-width':1.3},group);
      text(name+'  '+amount(d),tx,ty,leftAligned?'start':'end',color,true,group);
    }
    marker=add('circle',{r:7,stroke:ink,'stroke-width':2,fill:'white','pointer-events':'none'},svg);
    stage.replaceChildren(svg,tip);
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number(log))));
    const mode = log ? 'logarithmic' : 'linear';
    note.textContent = (log ? 'Each step up the scale doubles peak weekly interest.' : 'Each dot is a movie, ranked by peak weekly interest.')
      + ' Despicable Me 3 sets the baseline at 1×.';
    const url=urls[Number(log)];
    if (image.src!==url) image.src=url;
    expand.href=download.href=url;
    download.download=url.split('/').pop();
    download.title='Download '+mode+' chart as PNG';
    download.setAttribute('aria-label',download.title);
    expand.setAttribute('aria-label','Open full-size '+mode+' peak chart');
    render();
  }

  function render() {
    const d = hovered || selected;
    const active = d || movies[0];
    stage.setAttribute('aria-valuenow',active.rank);
    stage.setAttribute('aria-valuetext',active.name+', '+rank(active)+', peak '+amount(active));
    marker.setAttribute('visibility',d?'visible':'hidden');
    tip.hidden=!d;
    details.textContent=selected ? rank(selected)+' · '+amount(selected)+' the peak of Despicable Me 3'
      : 'Select a movie to see its peak and rank.';
    if (!d) return;
    marker.setAttribute('cx',d.x);
    marker.setAttribute('cy',d.y);
    tip.replaceChildren(create('strong','',d.name),span('',rank(d)+' · '+amount(d)));
    const factor=svg.clientWidth/width;
    const px=d.x*factor, py=d.y*factor;
    tip.style.left=Math.max(0,Math.min(svg.clientWidth-tip.offsetWidth,px-tip.offsetWidth/2))+'px';
    // The reference labels sit above the curve. Use the shaded area when there's room.
    const below = py + tip.offsetHeight + 14 < (narrow ? 366 : 326)*factor;
    tip.style.top=(below ? py+14 : py-tip.offsetHeight-14)+'px';
  }
  function choose(d) {
    selected=d;
    hovered=null;
    select.value=d?.name || '';
    render();
  }
  function hit(e) {
    const tag=e.target.closest('[data-rank]');
    if (tag) return movies[Number(tag.dataset.rank)-1];
    const box=svg.getBoundingClientRect(), factor=box.width/width;
    let best=e.pointerType==='touch'?24:15, match;
    for (const d of movies) {
      const distance=Math.hypot(e.clientX-box.left-d.x*factor,e.clientY-box.top-d.y*factor);
      if (distance<best) { best=distance; match=d; }
    }
    return match;
  }
  select.onchange=()=>choose(movies.find(d=>d.name===select.value));
  stage.onpointermove=e=>{
    if (e.pointerType==='touch') return;
    const d=hit(e);
    if (hovered!==d) { hovered=d; render(); }
  };
  stage.onpointerleave=()=>{ hovered=null; render(); };
  stage.onclick=e=>{
    const d=hit(e);
    if (d || selected) choose(selected===d ? null : d);
    else expand.click();
  };
  stage.onfocus=()=>{ if (!selected && stage.matches(':focus-visible')) choose(movies[0]); };
  stage.onkeydown=e=>{
    const r=(selected || movies[0]).rank;
    const keys={ArrowLeft:r-1,ArrowRight:r+1,ArrowDown:r-1,ArrowUp:r+1,
      Home:1,End:movies.length,PageUp:r+10,PageDown:r-10};
    if (!Object.hasOwn(keys,e.key)) return;
    e.preventDefault();
    choose(movies[Math.max(1,Math.min(movies.length,keys[e.key]))-1]);
  };
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape' && !document.querySelector('dialog[open]')) choose(null);
  });
  document.addEventListener('pointerdown',e=>{
    if (!chart.contains(e.target) && (selected || hovered)) choose(null);
  });
  image.removeAttribute('srcset');
  image.loading='eager';
  chart.append(title,note,header,stage,controls,credit);
  chart.classList.add('relevance-plot','movie-peak');
  draw();
  new ResizeObserver(()=>{
    if ((stage.clientWidth<590)!==narrow) draw();
    else if (hovered || selected) render();
  }).observe(stage);
})();
