(() => {
  'use strict';
  const $ = (selector, root=document) => root.querySelector(selector);
  const state = { view: 'live', slot: null, archive: null, live: [], items: [], hidePolitics: false, summary: null };
  let loadSequence = 0;
  const PREF_KEY = 'public-memory-reader-preferences';
  const defaults = { theme: 'light', font: 'classic', 'text-size': 'standard' };
  const allowed = { theme: ['light','dark'], font: ['classic','sans','serif'], 'text-size': ['small','standard','large','xlarge'] };

  const injectedStyle = document.createElement('style');
  injectedStyle.textContent = `
    .masthead-actions{display:flex;align-items:center;gap:.65rem}.masthead-actions .pill-button{min-height:38px;padding:.4rem .75rem;font-size:.82rem}
    .theme-switch{display:inline-flex;align-items:center;gap:.12rem;padding:.13rem;border:1px solid var(--line);border-radius:999px;background:var(--canvas)}
    .theme-button{display:grid;place-items:center;width:30px;height:30px;padding:0;border:0;border-radius:50%;background:transparent;color:var(--muted);cursor:pointer}
    .theme-button .icon{width:15px;height:15px}.theme-button[aria-pressed="true"]{background:var(--surface-raised);color:var(--ink);box-shadow:var(--shadow-sm)}
    .news-nav{display:flex;align-items:center;gap:clamp(.8rem,2.4vw,1.5rem);margin:.35rem 0 0;border-bottom:1px solid var(--line)}
    .news-nav-link,.text-nav-link{padding:.35rem 0;border:0;background:transparent;color:var(--muted);font:600 .94rem/1.5 var(--font-sans);cursor:pointer;white-space:nowrap}
    .news-nav-link[aria-current="page"]{color:var(--accent-strong);font-weight:800;box-shadow:inset 0 -2px var(--accent)}
    .text-nav{display:flex;align-items:center;gap:.42rem;margin:.25rem 0 .65rem;color:var(--line-strong);font:.82rem/1.5 var(--font-sans)}
    .text-nav-link{padding:.1rem 0;font-size:.84rem;font-weight:500}.text-nav-link[aria-current="true"]{color:var(--accent-strong);font-weight:800;text-decoration:underline;text-decoration-thickness:2px;text-underline-offset:.25rem}
    .news-nav-link:hover,.text-nav-link:hover{color:var(--link)}.news-nav button:focus-visible,.text-nav button:focus-visible{outline-offset:2px}
    .news-controls-row{display:flex;align-items:center;justify-content:space-between;gap:.75rem;margin:.5rem 0 .8rem}
    .reader-tools{flex:0 1 auto;width:max-content;max-width:100%;margin:0;color:var(--muted);font:.8rem/1.4 var(--font-sans)}
    .reader-tools summary{display:inline-flex;align-items:center;min-height:32px;padding:.2rem .65rem;border:1px solid var(--line);border-radius:999px;background:var(--surface);cursor:pointer}
    .reader-tool-controls{display:flex;flex-wrap:wrap;gap:.3rem .6rem;padding:.3rem 0}.reader-tool-controls .segmented-control{margin:.25rem 0}.reader-tools .segment{min-height:34px;padding:.3rem .65rem;font-size:.78rem}
    .feed-tools{display:flex;align-items:center;justify-content:flex-end;gap:.6rem;min-width:0;font:500 .78rem/1.35 var(--font-sans)}
    .compact-toggle{display:inline-flex;align-items:center;gap:.35rem;white-space:nowrap;color:var(--muted);cursor:pointer}.compact-toggle input{width:14px;height:14px;margin:0;accent-color:var(--accent)}
    #feed-status{white-space:nowrap;font-size:.76rem}.digest-summary{margin:.25rem 0 .8rem;padding:.7rem 1rem;border-left:3px solid var(--fact-edge);border-radius:0 var(--radius-sm) var(--radius-sm) 0;background:var(--summary)}
    .digest-summary h3{margin:.05rem 0 .25rem;font-size:1rem}.digest-summary p{margin:.15rem 0 .4rem}.digest-summary ol{margin:.3rem 0 0;padding-left:1.35rem}.digest-summary li{margin:.15rem 0}
    .system-status-section{margin:2rem 0 0;padding-top:.7rem;border-top:1px solid var(--line);color:var(--muted);font:.85rem/1.5 var(--font-sans)}.system-status-section>summary{cursor:pointer}.system-status-section .dashboard{margin:.7rem 0}
    .news-section [hidden]{display:none!important}.article-reader-tools{margin:.5rem 0 1rem}
    @media(max-width:42rem){.masthead-actions{gap:.35rem}.masthead-actions .pill-button{min-height:34px;padding:.3rem .55rem;font-size:.74rem}.theme-button{width:28px;height:28px}.news-nav{gap:.85rem}.news-nav-link{font-size:.88rem}.news-controls-row{align-items:flex-start;gap:.35rem;flex-wrap:wrap}.feed-tools{margin-left:auto}.reader-tools[open] .reader-tool-controls{position:relative}}
  `;
  document.head.append(injectedStyle);

  const readPreferences = () => {
    try { const saved = JSON.parse(localStorage.getItem(PREF_KEY) || '{}'); return Object.fromEntries(Object.keys(defaults).map(k => [k, allowed[k].includes(saved[k]) ? saved[k] : defaults[k]])); }
    catch { return { ...defaults }; }
  };
  function applyPreferences(prefs, persist=false) {
    const root = document.documentElement;
    root.dataset.theme = prefs.theme; root.dataset.font = prefs.font; root.dataset.textSize = prefs['text-size'];
    document.querySelectorAll('.preference-button').forEach(button => button.setAttribute('aria-pressed', String(prefs[button.dataset.pref] === button.dataset.value)));
    // Navigation active state is derived only from the displayed page/view.
    syncNavigation();
    if (persist) { try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch { /* Storage may be disabled. */ } }
  }
  let preferences = readPreferences();
  function syncNavigation() {
    document.querySelectorAll('[data-view]').forEach(button => button.setAttribute('aria-current', String(button.dataset.view === state.view ? 'page' : 'false')));
    document.querySelectorAll('[data-slot]').forEach(button => button.setAttribute('aria-current', String(state.view === 'today' && button.dataset.slot === state.slot)));
    document.querySelectorAll('[data-archive]').forEach(button => button.setAttribute('aria-current', String(state.view === 'history' && button.dataset.archive === state.archive)));
  }
  applyPreferences(preferences);
  document.addEventListener('click', event => {
    const button = event.target.closest('.preference-button');
    if (!button || !allowed[button.dataset.pref]?.includes(button.dataset.value)) return;
    preferences = { ...preferences, [button.dataset.pref]: button.dataset.value }; applyPreferences(preferences, true);
  });
  window.addEventListener('storage', event => { if (event.key === PREF_KEY) { preferences = readPreferences(); applyPreferences(preferences); } });

  const escText = value => String(value ?? '');
  const bytes = value => { const n=Number(value);if(!Number.isFinite(n)||n<0)return '未提供';const units=['B','KB','MB','GB','TB'];let x=n,i=0;while(x>=1024&&i<units.length-1){x/=1024;i+=1;}return `${x.toFixed(i?1:0)} ${units[i]}`; };
  async function json(path) { const response=await fetch(path,{cache:'no-store'});if(!response.ok)throw new Error(`${path}: HTTP ${response.status}`);return response.json(); }
  const hasHome = Boolean($('#story-list')); if (!hasHome) return;
  function displayStatus(data) {
    const remaining=data.remaining,ratio=Number.isFinite(Number(data.ratio_remaining))?Math.max(0,Math.min(1,Number(data.ratio_remaining))):null;
    $('#quota-remaining').textContent=ratio===null?(remaining==null?'未提供':String(remaining)):`${Math.round(ratio*100)}%`;
    $('#quota-detail').textContent=data.limit==null?'AI 額度上限未設定':`剩餘 ${remaining??'—'} / ${data.limit} 次`;
    $('#storage-used').textContent=bytes(data.storage_bytes);$('#storage-detail').textContent=data.storage_limit_bytes==null?'容量上限未設定':`上限 ${bytes(data.storage_limit_bytes)}`;
    $('#system-mode').textContent=escText(data.mode||'狀態未知');$('#status-updated').textContent=data.date?`狀態日期：${data.date}`:'';
  }
  function isPurePolitical(item) { const category=String(item.category||'').toLowerCase();return item.pure_political===true||item.political_opinion===true||['political_opinion','politics_attack','election_attack','政治攻防','政治口水'].includes(category); }
  function createSourceLink(source) {
    if(!source||typeof source!=='object')return null;
    try { const url=new URL(String(source.url||''),location.href);if(url.protocol!=='https:')return null;const a=document.createElement('a');a.href=url.href;a.rel='noopener noreferrer';a.target='_blank';a.textContent=String(source.publisher||source.name||'來源');return a; } catch { return null; }
  }
  function appendTextWithPeople(target,text,people) {
    const value=escText(text),aliases=[];
    (Array.isArray(people)?people:[]).forEach(person=>{if(!person||typeof person!=='object'||!person.id)return;[person.display_name,...(Array.isArray(person.aliases)?person.aliases:[])].filter(Boolean).forEach(name=>aliases.push({name:String(name),id:String(person.id)}));});
    aliases.sort((a,b)=>b.name.length-a.name.length);if(!aliases.length){target.textContent=value;return;}
    const pattern=new RegExp(aliases.map(x=>x.name.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|'),'g');let cursor=0,match;
    while((match=pattern.exec(value))){target.append(document.createTextNode(value.slice(cursor,match.index)));const person=aliases.find(x=>x.name===match[0]),link=document.createElement('a');link.href=`./politician.html?id=${encodeURIComponent(person.id)}`;link.textContent=match[0];link.setAttribute('aria-label',`${match[0]}：查看人物連結查證檔案`);target.append(link);cursor=match.index+match[0].length;}
    target.append(document.createTextNode(value.slice(cursor)));
  }
  function card(item) {
    const article=document.createElement('article');article.className='story-card';const title=document.createElement('h2'),link=document.createElement('a');
    link.href=`./article.html?id=${encodeURIComponent(String(item.event_id||item.id||''))}`;link.textContent=escText(item.headline||item.title||'未命名報導');title.append(link);article.append(title);
    const summary=document.createElement('p');appendTextWithPeople(summary,item.summary||item.standfirst||'',item.people||item.entities);article.append(summary);
    const meta=document.createElement('div');meta.className='meta-row';[item.category,item.published_at,item.status].filter(Boolean).forEach(x=>{const span=document.createElement('span');span.textContent=escText(x);meta.append(span);});article.append(meta);
    if(Array.isArray(item.sources)&&item.sources.length){const sources=document.createElement('p');sources.className='meta-row';sources.append(document.createTextNode('來源：'));item.sources.slice(0,5).forEach((source,index)=>{if(index)sources.append(document.createTextNode('・'));const anchor=createSourceLink(source);sources.append(anchor||document.createTextNode(String(source?.publisher||'來源')));});article.append(sources);}
    return article;
  }
  const slotLabels={morning:'早刊',noon:'午刊',evening:'晚刊',night:'夜刊'};
  function renderDigest(items) {
    const panel=$('#digest-summary');if(!panel)return;panel.replaceChildren();
    const heading=document.createElement('h3');heading.textContent=`${slotLabels[state.slot]||'本日'}｜本日重點摘要`;panel.append(heading);
    const summary=state.summary;const intro=document.createElement('p');
    intro.textContent=summary?.item_count!=null?`本時段共 ${summary.item_count} 則報導，以下為重點懶人包。`:items.length?`本時段整理 ${items.length} 則已發布報導，以下列出優先閱讀重點。`:'這個時段目前沒有已發布報導；仍可切換其他時段或查看即時新聞。';panel.append(intro);
    const highlights=Array.isArray(summary?.highlights)&&summary.highlights.length?summary.highlights:items.slice(0,5).map(item=>({headline:item.headline||item.title,summary:item.summary,people:item.people||item.entities}));
    if(highlights.length){const list=document.createElement('ol');highlights.slice(0,5).forEach(item=>{const li=document.createElement('li'),title=document.createElement('strong');title.textContent=escText(item.headline||'未命名報導');li.append(title);if(item.summary){li.append(document.createTextNode(' — '));const text=document.createElement('span');appendTextWithPeople(text,item.summary,item.people||item.entities);li.append(text);}list.append(li);});panel.append(list);}
  }
  function render() {
    const container=$('#story-list');container.replaceChildren();const items=state.items.filter(item=>!(state.hidePolitics&&isPurePolitical(item)));
    if(!items.length){const empty=document.createElement('p');empty.className='empty';empty.textContent=state.view==='today'?'這個時段目前沒有已發布報導；請試試其他時段。':state.view==='history'?'此歷史刊期目前沒有已發布報導。':state.hidePolitics?'目前沒有符合篩選條件的新聞。':'目前沒有可顯示的新聞。';container.append(empty);}else items.forEach(item=>container.append(card(item)));
    $('#feed-status').textContent=`${items.length} 則報導`;drawChart(items);
    const digest=$('#digest-summary');digest.hidden=state.view!=='today';if(state.view==='today')renderDigest(items);
    syncNavigation();
  }
  function drawChart(items) {
    const svg=$('#coverage-chart');while(svg.firstChild)svg.removeChild(svg.firstChild);const labels=['00–05','06–11','12–17','18–23'],counts=[0,0,0,0];
    items.forEach(item=>{const date=new Date(item.published_at||item.published||'');if(Number.isNaN(date.getTime()))return;counts[Math.min(3,Math.floor(date.getHours()/6))]+=1;});
    const max=Math.max(1,...counts),NS='http://www.w3.org/2000/svg';const add=(name,attrs,text)=>{const node=document.createElementNS(NS,name);Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,String(v)));if(text)node.textContent=text;svg.append(node);};
    add('title',{},'新聞發布時間分布');add('line',{x1:48,y1:182,x2:620,y2:182,stroke:'currentColor','stroke-width':1});
    counts.forEach((value,i)=>{const x=76+i*139,height=value?115*value/max:2;add('rect',{x,y:180-height,width:66,height,rx:8,fill:'var(--accent)'});add('text',{x:x+33,y:204,'text-anchor':'middle',fill:'currentColor','font-size':14},labels[i]);add('text',{x:x+33,y:168-height,'text-anchor':'middle',fill:'currentColor','font-size':14},String(value));});
  }
  function currentSlot() {
    const hour=Number(new Intl.DateTimeFormat('en-US',{timeZone:'Asia/Taipei',hour:'2-digit',hourCycle:'h23'}).format(new Date()));
    if(hour>=6&&hour<12)return'morning';if(hour>=12&&hour<18)return'noon';if(hour>=18&&hour<23)return'evening';return'night';
  }
  async function loadEdition(name, view) {
    const sequence=++loadSequence;state.view=view;state.items=[];state.summary=null;
    if(view==='today'){state.slot=name;state.archive=null;}else{state.archive=name;}
    syncNavigation();
    try{const data=await json(`./data/editions/${name}.json`);if(sequence!==loadSequence)return;state.items=Array.isArray(data.items)?data.items:[];state.summary=data.summary||null;}
    catch{if(sequence!==loadSequence)return;state.items=[];state.summary=null;}
    render();
  }
  function setView(view) {
    state.view=view;syncNavigation();$('#slot-nav').hidden=view!=='today';$('#history-nav').hidden=view!=='history';
    if(view==='live'){++loadSequence;state.archive=null;state.items=state.live;state.summary=null;render();return;}
    if(view==='today'){loadEdition(state.slot||currentSlot(),'today');return;}
    loadEdition(state.archive||'daily','history');
  }
  async function init() {
    const status=await Promise.allSettled([json('./data/system_status.json'),json('./data/quota.json')]),data=status[0].status==='fulfilled'?status[0].value:status[1].status==='fulfilled'?status[1].value:null;
    if(data)displayStatus(data);else{$('#quota-remaining').textContent='暫無資料';$('#storage-used').textContent='暫無資料';$('#system-mode').textContent='未知';}
    try{const live=await json('./data/live.json');state.live=Array.isArray(live.items)?live.items:[];state.items=state.live;state.slot=currentSlot();syncNavigation();render();}
    catch(error){$('#feed-status').textContent=`新聞資料暫不可用：${error.message}`;state.items=[];render();}
  }
  document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>setView(button.dataset.view)));
  document.querySelectorAll('[data-slot]').forEach(button=>button.addEventListener('click',()=>loadEdition(button.dataset.slot,'today')));
  document.querySelectorAll('[data-archive]').forEach(button=>button.addEventListener('click',()=>loadEdition(button.dataset.archive,'history')));
  const politics=$('#politics-toggle');if(politics)politics.addEventListener('change',()=>{state.hidePolitics=politics.checked;render();});
  syncNavigation();init();
})();
