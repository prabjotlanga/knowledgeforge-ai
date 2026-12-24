(()=>{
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
     y:{stacked,beginAtZero:true,suggestedMax:1,grid:{color:'#f0eff7'},ticks:{precision:0,maxTicksLimit:6}}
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
 function draw(d){
  const {chats,errors,series}=d
  $('empty').hidden=!!(chats+d.uploads)
  for(const id of ['stats','stages','quality','historyRows'])$(id).replaceChildren()
  const total=series.reduce((n,b)=>n+sum(b),0)
  metric('Chat requests',num(chats),num(d.uploads)+' uploads')
  metric('Chat success',pct(chats-errors,chats),num(errors)+' HTTP errors')
  metric('P95 latency',ms(d.p95),'End-to-end chat')
  metric('Reported tokens',num(total)+(d.partial?'+':''),d.partial?'Partial usage':'Chats and uploads')
  const times=Object.values(d.stages),max=Math.max(1,...times)
  ;['Query embedding','Vector search','LLM inference'].forEach((name,i)=>{
   detail('stages',name,ms(times[i]),times[i]/max,palette[i])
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
   add(tr,'td',ms(r.duration))
  }
  if(!d.recent.length)add(add($('historyRows'),'tr',''),'td','No requests yet').colSpan=6
  $('costNote').textContent=d.mode==='mantle'?'GPT-OSS cost unavailable · No Mantle price configured.':
    d.mode==='offline'?'Local search · No AWS charges.':'Estimated inference cost · '+money({nanoUSD:d.cost})
  chart('traffic',series,['chats','errors'],[palette[0],'#e25476'])
  chart('tokensChart',series,['input','output','embedding'],palette)
  $('updated').textContent=({mantle:'Bedrock Mantle',runtime:'Bedrock Runtime',offline:'Offline search'})[d.mode]+' · Updated '+local(d.now,{...clock,second:'2-digit'})
 }
 let generation=0
 async function refresh(){
  const ticket=++generation
  $('refresh').disabled=true
  try{
   const res=await fetch('/api/analytics?days='+$('period').value,{cache:'no-store'})
   if(!res.ok)throw Error()
   const data=await res.json()
   if(ticket===generation)draw(data)
  }catch{
   if(ticket===generation)$('updated').textContent='Could not refresh analytics. Try again.'
  }finally{if(ticket===generation)$('refresh').disabled=false}
 }
 function switchView(){
  const active=location.hash==='#analytics'
  document.body.classList.toggle('analytics',active)
  $('dashboard').hidden=!active
  $('scroll').hidden=active
  document.querySelector('footer').hidden=active
  $(active?'analyticsView':'chatView').setAttribute('aria-current','page')
  $(active?'chatView':'analyticsView').removeAttribute('aria-current')
  dismiss()
  if(active)refresh()
 }
 $('refresh').onclick=refresh
 $('period').onchange=refresh
 addEventListener('hashchange',switchView)
 setInterval(()=>{if(!$('dashboard').hidden&&!document.hidden&&!$('refresh').disabled)refresh()},30000)
 switchView()
})()
