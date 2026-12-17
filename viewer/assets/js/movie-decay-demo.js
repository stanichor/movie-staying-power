/* Interactive illustration of the equation in the math explanation. */
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const DEFAULTS = { weight: .30, rate: 1.45, exponent: .80, weeks: 13, time: 1 };
  const SERIES = [
    ['transient', 'Transient attention', '#205fc7'],
    ['sustained', 'Sustained attention', '#c74917'],
    ['total', 'Total interest', '#00796a'],
  ];

  function evaluate(t, weight, rate, exponent) {
    const transient = weight * Math.exp(-rate * t);
    const sustained = (1 - weight) * (1 + t) ** -exponent;
    return { transient, sustained, total: transient + sustained };
  }

  function curve(parameters, count = 520) {
    return Array.from({ length: count + 1 }, (_, i) => {
      const week = parameters.weeks * i / count;
      return { week, ...evaluate(week, parameters.weight, parameters.rate, parameters.exponent) };
    });
  }

  function path(points, field, width, height, margin) {
    const end = points[points.length - 1].week;
    return points.map((point, i) => {
      const x = margin.left + point.week / end * (width - margin.left - margin.right);
      const y = margin.top + (1 - point[field]) * (height - margin.top - margin.bottom);
      return `${i ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)}`;
    }).join('');
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { DEFAULTS, evaluate, curve, path };
  if (typeof document === 'undefined') return;

  function svgNode(tag, attributes, text) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const ink='#112e48', muted='#506980', grid='#dce6ef';
  const percent=(v,digits=2)=>Number((100*v).toFixed(digits))+'%';
  const format=v=>percent(v,v<.0001?3:2);
  const make=(tag,cls='',text='')=>{
    const el=document.createElement(tag);
    el.className=cls;
    el.textContent=text;
    return el;
  };
  const span=(cls,text)=>make('span',cls,text);
  const add=(parent,tag,attrs={},value)=>{
    const el=svgNode(tag,attrs,value);
    parent.append(el);
    return el;
  };
  const line=(el,x1,y1,x2,y2,stroke=grid,width=1)=>
    add(el,'line',{x1,y1,x2,y2,stroke,'stroke-width':width});
  const dot=(el,cx,cy,fill,r=4.6)=>add(el,'circle',{cx,cy,r,fill,stroke:'white','stroke-width':1.4});
  const text=(el,x,y,value,fill=muted,anchor='middle',size=13,bold=false)=>
    add(el,'text',{x,y,fill,'text-anchor':anchor,'font-size':size,'font-weight':bold?680:450,
      'dominant-baseline':'central'},value);
  function axes(svg,x,y,xt,yt,size=13,axis=true) {
    const left=x(0), right=x(xt.at(-1)), bottom=y(yt[0]);
    for (const t of xt) {
      line(svg,x(t),y(1),x(t),bottom+4);
      text(svg,x(t),bottom+17,t,muted,'middle',size);
    }
    for (const v of yt) {
      line(svg,left-4,y(v),right,y(v),v===yt[0]?'#adc1d2':grid);
      text(svg,left-7,y(v),format(v),muted,'end',size);
    }
    if (axis) text(svg,(left+right)/2,bottom+42,'Weeks since peak →',ink,'middle',size+1,true);
  }
  function downloadIcon(tag,label) {
    const icon=make(tag,'relevance-download');
    icon.title=label;
    icon.setAttribute('aria-label',label);
    icon.innerHTML='<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
    return icon;
  }
  function comparison() {
    const img=document.querySelector('.movie-math img[src$="/decay_comparison_linear.png"]');
    const link=img?.closest('a'), root=link?.closest('p');
    if(!root) return;
    const linear=img.src;
    const title=span('relevance-title'), heading=span(''), note=span('relevance-note');
    const download=downloadIcon('a','Download comparison as PNG');
    title.append(heading,download);
    const tools=span('decay-tools'), key=span('decay-key'), buttons=span('decay-switch');
    key.append(span('','Exponential'),span('','Power law'));
    buttons.setAttribute('role','group');
    buttons.setAttribute('aria-label','Attention scale');
    const stage=span('decay-stage'), tip=span('population-tip');
    tip.setAttribute('aria-hidden','true');
    stage.tabIndex=0;
    stage.setAttribute('role','slider');
    stage.setAttribute('aria-label','Compare attention remaining by week since peak');
    stage.setAttribute('aria-valuemin','0');
    stage.setAttribute('aria-valuemax','15');
    const table=span('decay-table');
    table.setAttribute('role','table');
    table.setAttribute('aria-label','Share of initial attention remaining');
    const credit=span('figure-credit');
    credit.append(span('','Illustration · λ = ln 2 and k = 1'),make('strong','','stanichor.net · Dec 2026'));
    const functions=[t=>2**-t,t=>1/(1+t)];
    const values=t=>functions.map(f=>format(f(t)));
    let log=false, week=1, active=false, svg, x, y, cursor, base;
    for (const [i,name] of ['Linear','Logarithmic'].entries()) {
      const button=make('button','',name);
      button.type='button';
      button.onclick=()=>{log=Boolean(i); draw();};
      buttons.append(button);
    }
    tools.append(make('strong','','Attention remaining'),key,buttons);
    function milestones(narrow) {
      const times=[0,1,3,7,15];
      const rows=[['Week','Exponential','Power law'],...times.map(t=>[t,...values(t)])];
      // On a phone, use one row per milestone so 0.003% stays legible.
      const transposed=rows[0].map((_,i)=>rows.map(row=>row[i]));
      table.classList.toggle('vertical',narrow);
      table.replaceChildren();
      (narrow?rows:transposed).forEach((items,i)=>{
        const row=span('');
        row.setAttribute('role','row');
        items.forEach((value,j)=>{
          const cell=span('',value);
          cell.setAttribute('role',!i?'columnheader':!j?'rowheader':'cell');
          row.append(cell);
        });
        table.append(row);
      });
    }
    function inspect(t,show=true) {
      active=show;
      week=Math.max(0,Math.min(15,t));
      const [exponential,power]=values(week);
      stage.setAttribute('aria-valuenow',week);
      stage.setAttribute('aria-valuetext','Week '+week+'. Exponential '+exponential+'. Power law '+power+'.');
      cursor.replaceChildren();
      tip.hidden=!active;
      base.setAttribute('visibility',active?'hidden':'visible');
      if(!active) return;
      line(cursor,x(week),y(1),x(week),y(log ? .00001 : 0),muted).setAttribute('stroke-dasharray','4 3');
      functions.forEach((f,i)=>dot(cursor,x(week),y(f(week)),SERIES[i][2],5));
      tip.replaceChildren(make('strong','','Week '+week));
      for(const [name,value] of [['Exponential',exponential],['Power law',power]]) {
        const row=span('',name);
        row.append(make('b','',value));
        tip.append(row);
      }
      const px=x(week)*svg.clientWidth/svg.viewBox.baseVal.width;
      tip.style.left=(px<svg.clientWidth/2?svg.clientWidth-tip.offsetWidth:0)+'px';
      tip.style.top=(week<=2?svg.clientHeight-tip.offsetHeight-58:5)+'px';
    }
    function draw() {
      const w=Math.max(260,stage.clientWidth);
      const compact=w<590;
      const width=compact?Math.max(288,w):824;
      const left=log?64:compact?42:61, right=width-(log&&!compact?178:compact?12:32);
      const bottom=log?294:242;
      x=t=>left+(right-left)*t/15;
      y=v=>log?16-Math.log10(v)*(bottom-16)/5:bottom-(bottom-16)*v;
      svg=svgNode('svg',{viewBox:'0 0 '+width+' '+(bottom+57),'aria-hidden':'true',class:'decay-plot'});
      axes(svg,x,y,compact?[0,3,6,9,12,15]:[0,1,3,5,7,9,11,13,15],
        log?[.00001,.0001,.001,.01,.1,1]:[0,.25,.5,.75,1],compact?11.5:13);
      for (const i of [1,0]) {
        const points=Array.from({length:601},(_,n)=>{
          const t=n/40;
          return x(t)+','+y(functions[i](t));
        });
        add(svg,'polyline',{points:points.join(' '),fill:'none',stroke:SERIES[i][2],'stroke-width':compact?2.6:3.6});
      }
      base=add(svg,'g');
      for (const t of log?[15]:[1,3,7,15]) {
        functions.forEach((f,i)=>dot(base,x(t),y(f(t)),SERIES[i][2],compact?3.6:4.6));
      }
      if(log){
        const [low,high]=functions.map(f=>y(f(15)));
        const b=right+(compact?-10:20);
        line(base,b,high,b,low,'#91abc0',1.6);
        for (const mark of [low,high]) line(base,b-6,mark,b+6,mark,muted,1.5);
        const anchor=compact?'end':'start', tx=b+(compact?-6:14);
        text(base,tx,high-(compact?17:0),'6.25%',SERIES[1][2],anchor,compact?13:16,true);
        text(base,tx,low+(compact?14:0),'0.003%',SERIES[0][2],anchor,compact?13:16,true);
        const center=(high+low)/2-(compact?23:0);
        text(base,tx,center-9,'2,048×',ink,anchor,compact?16:24,true);
        text(base,tx,center+12,'as much',muted,anchor,compact?12:14);
      } else {
        line(base,x(1)+5,y(.5)-4,x(1)+35,y(.5)-40,muted);
        text(base,x(1)+40,y(.5)-44,'50% after one week',ink,'start',compact?12:14,true);
      }
      cursor=add(svg,'g');
      stage.replaceChildren(svg,tip);
      heading.textContent=log?'After 15 weeks, the power law retains 2,048 times as much':'Two curves with the same first half-life';
      note.textContent=log?'On this logarithmic scale, each step down leaves a tenth as much attention.':
        'Both lose half their attention in week one. Only the exponential keeps halving every week.';
      [...buttons.children].forEach((btn,i)=>btn.setAttribute('aria-pressed',Boolean(i)===log));
      table.hidden=log;
      if(!log) milestones(w<440);
      const url=log?linear.replace('_linear.png','_log.png'):linear;
      if(img.src!==url) img.src=url;
      download.href=link.href=url;
      download.download=url.split('/').pop();
      link.setAttribute('aria-label','Open full-size '+(log?'logarithmic':'linear')+' decay comparison');
      inspect(week,active);
    }
    function inspectPointer(e) {
      const box=svg.getBoundingClientRect();
      const px=(e.clientX-box.left)*svg.viewBox.baseVal.width/box.width;
      inspect(Math.round((px-x(0))*15/(x(15)-x(0))));
    }
    stage.onpointermove=e=>{if(e.pointerType!=='touch'||e.buttons) inspectPointer(e);};
    stage.onclick=inspectPointer;
    stage.onpointerleave=e=>{if(e.pointerType!=='touch') inspect(week,false);};
    stage.onfocus=()=>{if(stage.matches(':focus-visible')) inspect(week);};
    stage.onblur=()=>inspect(week,false);
    stage.onkeydown=e=>{
      const keys={ArrowRight:week+1,ArrowUp:week+1,ArrowLeft:week-1,ArrowDown:week-1,Home:0,End:15};
      if(e.key==='Escape') inspect(week,false);
      if(Object.hasOwn(keys,e.key)){e.preventDefault();inspect(keys[e.key]);}
    };
    document.addEventListener('pointerdown',e=>{if(active&&!stage.contains(e.target)) inspect(week,false);});
    img.removeAttribute('srcset');
    img.loading='eager';
    root.append(title,note,tools,stage,table,credit);
    root.classList.add('relevance-plot','decay-figure','decay-comparison');
    draw();
    let lastWidth;
    new ResizeObserver(([entry])=>{
      const width=entry.contentRect.width;
      if(width && width!==lastWidth){lastWidth=width;draw();}
    }).observe(root);
  }

  function mount(root) {
    const get=key=>root.querySelector('[data-demo="'+key+'"]');
    const chart=get('chart'), time=get('time');
    const fallback=document.querySelector('.movie-math img[src$="/decay_components.png"]')?.closest('p');
    const params=()=>Object.fromEntries(Object.keys(DEFAULTS).map(k=>[k,Number(get(k).value)]));
    const titles=SERIES.map(([,name,color])=>{
      const el=span('decay-panel');
      el.style.setProperty('--series',color);
      const label=span('',name), value=make('output');
      value.setAttribute('aria-label',name);
      el.append(label,value);
      chart.append(el);
      return {el,label,value};
    });
    const download=downloadIcon('button','Download current model as PNG');
    download.type='button';
    root.querySelector('.relevance-title').append(download);
    const modelPercent=v=>v>0&&v<.00005?'<0.01%':percent(v);
    function panel(i,p,points,mobile) {
      const [key,name,color]=SERIES[i];
      const width=mobile?265:250, height=mobile?125:219;
      const margin={left:44,right:mobile?16:25,top:11,bottom:mobile?26:56};
      const x=t=>margin.left+t/p.weeks*(width-margin.left-margin.right);
      const y=v=>height-margin.bottom-v*(height-margin.bottom-margin.top);
      const svg=svgNode('svg',{class:'decay-plot',viewBox:'0 0 '+width+' '+height,role:'img','aria-label':name});
      axes(svg,x,y,[0,Math.round(p.weeks/2),p.weeks],[0,.5,1],mobile?13:12,!mobile);
      const d=path(points,key,width,height,margin);
      add(svg,'path',{d:d+' L'+x(p.weeks)+','+y(0)+' L'+x(0)+','+y(0)+' Z',fill:color,'fill-opacity':.095});
      add(svg,'path',{d,stroke:color,'stroke-width':2.9,fill:'none','stroke-linejoin':'round','data-curve':key});
      const guide=line(svg,0,y(1),0,y(0),muted);
      guide.setAttribute('stroke-dasharray','3 3');
      const marker=dot(svg,0,0,color,5);
      const update=(t,v)=>{
        guide.setAttribute('x1',x(t));guide.setAttribute('x2',x(t));
        marker.setAttribute('cx',x(t));marker.setAttribute('cy',y(v));
        svg.setAttribute('aria-label',name+', week '+t+', '+modelPercent(v)+' of initial total');
      };
      return {svg,update};
    }
    let plots=[];
    function setWeek(t) {
      time.value=t;
      const p=params();
      const values=evaluate(p.time,p.weight,p.rate,p.exponent);
      get('time-value').textContent='Week '+p.time;
      const readable=[];
      SERIES.forEach(([key,name],i)=>{
        plots[i].update(p.time,values[key]);
        titles[i].value.textContent=modelPercent(values[key]);
        readable.push(name+' '+modelPercent(values[key]));
      });
      time.setAttribute('aria-valuetext','Week '+p.time+'. '+readable.join(', '));
    }
    function render() {
      const p=params(), points=curve(p);
      time.max=p.weeks;
      const rows=[
        ['weight',percent(p.weight),percent(1-p.weight)+' sustained at the peak'],
        ['rate',p.rate.toFixed(2),'Hype half-life　'+(Math.LN2/p.rate).toFixed(2)+' weeks'],
        ['exponent',p.exponent.toFixed(2),'Loss per doubling of (1 + t)　'+percent(1-2**-p.exponent,1)]
      ];
      for(const [key,value,description] of rows){
        get(key+'-value').textContent=value;
        get(key).nextElementSibling.textContent=description;
      }
      plots=titles.map(({el,label,value},i)=>{
        const view=panel(i,p,points,chart.clientWidth<=599);
        el.replaceChildren(label,view.svg,value);
        return view;
      });
      setWeek(Math.min(p.time,p.weeks));
      window.chartData?.table(root.querySelector('.decay-parameters'),'Weekly interest as a percentage of initial total',
        ['Week',...SERIES.map(([,name])=>name)],()=>curve(p,p.weeks).map(v=>[v.week,...SERIES.map(([key])=>modelPercent(v[key]))]));
    }

    // Draw the same plots at a fixed width for a portable snapshot, including the selected week.
    async function saveModel() {
      const p=params(), values=evaluate(p.time,p.weight,p.rate,p.exponent), points=curve(p);
      const svg=svgNode('svg',{width:2640,height:1308,viewBox:'0 0 880 436','font-family':'system-ui, sans-serif'});
      add(svg,'rect',{width:880,height:436,fill:'white'});
      text(svg,28,32,'Two kinds of attention, one curve',ink,'start',24,true);
      text(svg,28,64,'Share of initial attention at week '+p.time+'   ·   w = '+percent(p.weight)+'   ·   λ = '+p.rate.toFixed(2)+'   ·   k = '+p.exponent.toFixed(2),muted,'start',15);
      SERIES.forEach(([key,name,color],i)=>{
        const x=28+i*287;
        const view=panel(i,p,points,false);
        view.update(p.time,values[key]);
        text(svg,x,104,name,color,'start',16,true);
        if(i) text(svg,x-18,220,i===1?'+':'=',muted,'middle',24,true);
        for (const [attr,num] of Object.entries({x,y:118,width:250,height:219})) view.svg.setAttribute(attr,num);
        svg.append(view.svg);
        text(svg,x+125,356,modelPercent(values[key]),color,'middle',22,true);
      });
      line(svg,28,390,852,390);
      text(svg,28,412,'Illustrative decay model',muted,'start',13);
      text(svg,852,412,'stanichor.net · Dec 2026',muted,'end',13,true);
      const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml'}));
      try {
        const img=new Image();
        img.src=url;
        await img.decode();
        const canvas=document.createElement('canvas');
        canvas.width=2640;canvas.height=1308;
        canvas.getContext('2d').drawImage(img,0,0);
        const link=make('a');
        link.download='decay_components.png';
        link.href=canvas.toDataURL('image/png');
        link.click();
      } finally { URL.revokeObjectURL(url); }
    }
    download.onclick=saveModel;
    time.oninput=()=>setWeek(time.value);
    for(const key of ['weight','rate','exponent','weeks']) get(key).oninput=render;
    get('reset').onclick=()=>{
      for (const [key,v] of Object.entries(DEFAULTS)) get(key).value=v;
      render();
    };
    render();
    root.hidden=false;
    if(fallback) fallback.hidden=true;
    let narrow=true;
    new ResizeObserver(([entry])=>{
      const width=entry.contentRect.width;
      if(width && (width<=599)!==narrow){narrow=width<=599;render();}
    }).observe(chart);
  }

  if(window.ResizeObserver) {
    comparison();
    document.querySelectorAll('[data-decay-demo]').forEach(mount);
  }
})();
