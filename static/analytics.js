function feedbackControls(box,id){
 if(!id)return
 const group=add(box,'div','','feedback')
 const yes=add(group,'button','Helpful'),no=add(group,'button','Not helpful')
 const reason=add(group,'select','')
 reason.setAttribute('aria-label','Reason for negative feedback')
 reason.hidden=true
 for(const label of ['Unhelpful','Incorrect','Incomplete','Wrong citation','Irrelevant','Unsupported','Slow']){
  add(reason,'option',label==='Unhelpful'?'Choose reason (optional)':label).value=label
 }
 const note=add(group,'span','')
 note.setAttribute('role','status')
 let current=null
 async function save(rating){
  yes.disabled=no.disabled=reason.disabled=true
  try{
   const response=await fetch('/api/feedback/'+id,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({rating})})
   if(!response.ok)throw Error()
   current=rating
   note.textContent=rating?'Saved':'Removed'
  }catch{note.textContent='Unable to save rating'}
  finally{
   yes.disabled=no.disabled=reason.disabled=false
   reason.hidden=!current||current==='Helpful'
   reason.value=reason.hidden?'Unhelpful':current
   yes.setAttribute('aria-pressed',current==='Helpful')
   no.setAttribute('aria-pressed',!reason.hidden)
  }
 }
 yes.onclick=()=>save(current==='Helpful'?null:'Helpful')
 no.onclick=()=>save(reason.hidden?'Unhelpful':null)
 reason.onchange=()=>save(reason.value)
}

;(()=>{
 const graphs={}
 const num=n=>n.toLocaleString()
 const ms=n=>n==null?'—':n>=1000?(n/1000).toFixed(2)+' s':Math.round(n)+' ms'
 const pct=(n,d)=>d?(100*n/d).toFixed(1)+'%':'—'
 const local=(ts,options)=>new Date(ts*1000).toLocaleString(undefined,options)
 const clock={hour:'2-digit',minute:'2-digit'}
 const date={month:'short',day:'numeric'}
 const palette=['#7055ed','#13a998','#e79b36']
 function chart(id,bins,keys,colors){
  const hourly=$('period').value==='1'
  const labels=bins.map(b=>local(b.ts,hourly?clock:date))
  const datasets=keys.map((key,i)=>({
   label:key,data:bins.map(b=>b[key]),backgroundColor:colors[i],
   borderRadius:4,maxBarThickness:34
  }))
  if(graphs[id]){
   graphs[id].data={labels,datasets}
   graphs[id].update('none')
   return
  }
  const stacked=id==='tokensChart'
  graphs[id]=new Chart($(id),{
   type:'bar',data:{labels,datasets},options:{
    maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},
    plugins:{legend:{display:false}},
    scales:{
     x:{stacked,grid:{display:false},ticks:{maxRotation:0,maxTicksLimit:5,font:{size:10}}},
     y:{stacked,beginAtZero:true,suggestedMax:id==="costChart"?undefined:1,grid:{color:'#f0eff7'},ticks:{precision:id==="costChart"?9:0,maxTicksLimit:6}}
    }
   }
  })
 }
 function metric(label,value,sub){
  const box=add($('stats'),'div',label,'panel metric')
  add(box,'strong',value)
  add(box,'small',sub)
 }
 function detail(section,label,value,ratio,color){
  const line=add($(section),'div','','detail')
  add(line,'span',label)
  add(line,'b',value)
  if(ratio!=null){
   const bar=add(add($(section),'div','','track'),'div','')
   bar.style.width=ratio*100+'%'
   bar.style.background=color
  }
 }
 const stages={context_ms:'Resolve context',parse_ms:'Parse & split',index_ms:'Embed & index',embed_ms:'Query embedding',search_ms:'Retrieval total',lexicon_ms:'Build BM25 index',vector_ms:'Vector search',bm25_ms:'BM25 search',fusion_ms:'Rank fusion',rerank_ms:'Reranking',prompt_ms:'Build evidence',inference_ms:'Model request',citation_ms:'Check citations',verify_ms:'Verify claims'}
 const usd=n=>n==null?'—':n===0?'$0':n<1000?'<$0.000001':'$'+(n/1e9).toFixed(n<1e7?6:4)
 const timing=n=>n>0&&n<1?n.toFixed(2)+' ms':ms(n)
 let page=1
 function trace(r){
  $('traceTitle').textContent=(r.action==='chat'?'Chat':'Upload')+' · '+ms(r.duration)
  $('traceSummary').textContent=[r.model||'Legacy request',local(r.ts),'HTTP '+r.status,r.upstream&&'AWS '+r.upstream,r.category,r.trace_id].filter(Boolean).join(' · ')
  const root=$('waterfall')
  root.replaceChildren()
  if(!r.spans.length)add(root,'p','No stage timings recorded for this request.')
  for(const [key,start,duration,failed] of r.spans){
   const row=add(root,'div','','spanRow')
   add(row,'span',(stages[key]||key)+(failed?' · failed':''))
   const bar=add(add(row,'div','','rail'),'i','')
   bar.style.left=100*start/Math.max(1,r.duration)+'%'
   bar.style.width=100*duration/Math.max(1,r.duration)+'%'
   bar.style.background=key==='search_ms'?'#aca0ec':key==='inference_ms'?palette[1]:palette[0]
   row.title='Started at +'+timing(start)
   add(row,'b',timing(duration))
  }
  $('traceUsage').textContent=[num(r.input)+' in',num(r.output)+' out',num(r.embedding)+' embedding',r.complete?'':'Partial usage',usd(r.cost)+' estimated',r.feedback].filter(Boolean).join(' · ')
  $('trace').showModal()
 }
 $('closeTrace').onclick=()=>$('trace').close()
 function breakdown(id,values,empty,color){
  const total=Object.values(values).reduce((a,b)=>a+b,0)
  if(!total)add($(id),'p',empty,'caption')
  for(const [label,n] of Object.entries(values))detail(id,label,num(n),n/total,color)
 }
 function draw(d){
  const {chats,errors,series}=d
  $('empty').hidden=!!(chats+d.uploads)
  for(const id of ['stats','stages','quality','historyRows','errorsByType','ratings','tokenDetails'])$(id).replaceChildren()
  const total=series.reduce((n,b)=>n+sum(b),0)
  metric('Chat requests',num(chats),num(d.uploads)+' uploads')
  metric('Chat success',pct(chats-errors,chats),num(errors)+' HTTP errors')
  metric('Reported tokens',num(total)+(d.partial?'+':''),d.partial?'Partial usage':'Chats and uploads')
  metric('Est. cost',usd(d.known_cost),d.unpriced?num(d.unpriced)+' unpriced requests':'USD · all requests')
  for(const p of [50,95,99])metric('P'+p+' latency',ms(d['p'+p]),'End-to-end chat')
  const rated=Object.values(d.feedback).reduce((a,b)=>a+b,0)
  metric('Helpful',pct(d.feedback.Helpful||0,rated),num(rated)+' ratings')
  const max=Math.max(1,...Object.values(d.stages))
  for(const [key,label] of Object.entries(stages)){
   const t=d.stages[key]
   if(t!=null)detail('stages',label,timing(t),t/max,key==='inference_ms'?palette[1]:palette[0])
  }
  add($('stages'),'p','Retrieval total includes search, fusion and reranking.','caption')
  breakdown('errorsByType',d.categories,'No errors in this period.','#de526f')
  breakdown('ratings',d.feedback,'Rate a reply in Chat to see feedback here.',palette[1])
  kinds.forEach((key,i)=>{
   const n=series.reduce((a,b)=>a+b[key],0)
   detail('tokenDetails',['Input','Output','Embedding'][i],num(n),n/(total||1),palette[i])
  })
  detail('quality','Queries with matches',pct(d.hits,d.retrievals),d.hits/(d.retrievals||1),palette[0])
  detail('quality','No matches',num(d.retrievals-d.hits))
  detail('quality','Valid citation IDs',d.answers?d.cited+' of '+d.answers:'—')
  detail('quality','Model answers',num(d.answers))
  for(const r of d.recent){
   const tr=add($('historyRows'),'tr','')
   add(tr,'td',local(r.ts,{...date,...clock,second:'2-digit'}))
   add(tr,'td',r.action==='chat'?'Chat':'Upload')
   const status=add(tr,'td','')
   add(status,'span',r.status,'code'+(r.status>=400?' bad':''))
   if(r.upstream>=400)add(status,'small',' · AWS '+r.upstream)
   add(tr,'td',r.passages??'—')
   add(tr,'td',num(sum(r))+(r.complete?'':'+'))
   add(tr,'td',usd(r.cost))
   add(tr,'td',ms(r.duration))
   const button=add(add(tr,'td',''),'button',r.trace_id?r.trace_id.slice(0,8):'Legacy')
   button.onclick=()=>trace(r)
   button.setAttribute('aria-label','Open trace '+button.textContent)
  }
  if(!d.recent.length)add(add($('historyRows'),'tr',''),'td','No matching requests').colSpan=8
  page=d.page
  $('pageInfo').textContent=num(d.matched)+(d.matched===1?' request':' requests')+' · Page '+page+' of '+d.pages
  $('prev').disabled=page===1
  $('next').disabled=page===d.pages
  $('costNote').textContent=d.mode==='offline'?'Local search · No AWS charges.':'Estimated from reported tokens. '+(d.unpriced?'Excludes unpriced requests.':'')
  chart('latencyChart',series,['p95'],['#7055ed'])
  chart('costChart',series.map(b=>({...b,cost:b.cost==null?null:b.cost/1e9})),['cost'],['#13a998'])
  chart('traffic',series,['chats','errors'],[palette[0],'#e25476'])
  chart('tokensChart',series,['input','output','embedding'],palette)
  $('updated').textContent=({mantle:'Bedrock Mantle',runtime:'Bedrock Runtime',offline:'Offline search'})[d.mode]+' · Updated '+local(d.now,{...clock,second:'2-digit'})
 }
 let generation=0
 async function refresh(){
  const ticket=++generation
  $('refresh').disabled=true
  try{
   const res=await fetch('/api/analytics?days='+$('period').value+'&scope='+$('scope').value+'&page='+page,{cache:'no-store'})
   if(!res.ok)throw Error()
   const data=await res.json()
   if(ticket===generation)draw(data)
  }catch{
   if(ticket===generation)$('updated').textContent='Could not refresh analytics. Try again.'
  }finally{if(ticket===generation)$('refresh').disabled=false}
 }
 function switchView(){
  const quality=location.hash==='#quality'
  const active=quality||location.hash==='#analytics'
  $('operations').hidden=quality
  $('qualityPage').hidden=!quality
  $('dashboard').scrollTop=0
  document.body.classList.toggle('analytics',active)
  $('dashboard').hidden=!active
  $('scroll').hidden=active
  document.querySelector('footer').hidden=active
  for(const view of ['chat','analytics','quality']){
   const link=$(view+'View')
   if(view===(quality?'quality':active?'analytics':'chat'))link.setAttribute('aria-current','page')
   else link.removeAttribute('aria-current')
  }
  dismiss()
  if(quality)loadQuality()
  else if(active)refresh()
 }
 $('refresh').onclick=refresh
 $('period').onchange=$('scope').onchange=()=>{page=1;refresh()}
 $('prev').onclick=()=>{page--;refresh()}
 $('next').onclick=()=>{page++;refresh()}
 addEventListener('hashchange',switchView)
 setInterval(()=>{if(!$('operations').hidden&&$('live').checked&&!$('trace').open&&!$('dashboard').hidden&&!document.hidden&&!$('refresh').disabled)refresh()},30000)
 switchView()
})()
