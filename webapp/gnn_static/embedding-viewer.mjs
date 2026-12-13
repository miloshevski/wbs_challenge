import {normalizeSearch, matchesSearch} from './ui-utils.mjs';
import {project3D, pickPoint} from './embedding-math.mjs';
const $ = id => document.getElementById(id);
const COLORS = {A:'#79d3ba',B:'#ef9e9c',C:'#f0bc6d',D:'#ba9bea',G:'#efa4ca',H:'#b8c873',J:'#88baf4',L:'#d893f4',M:'#73c8e1',N:'#f2a75c',P:'#c0b4f4',R:'#8ed783',S:'#efdd83',V:'#9baebd',Unclassified:'#91a4b4'};
const GROUP_NAMES = {A:'Digestive',B:'Blood',C:'Cardiovascular',D:'Dermatological',G:'Genitourinary',H:'Hormonal',J:'Anti-infective',L:'Antineoplastic',M:'Musculoskeletal',N:'Nervous system',P:'Antiparasitic',R:'Respiratory',S:'Sensory',V:'Various',Unclassified:'No ATC'};
export class EmbeddingViewer {
  constructor() {
    this.canvas = $('embedding-canvas'); this.context = this.canvas.getContext('2d');
    this.camera = {yaw:.45,pitch:-.25,zoom:1,panX:0,panY:0};
    this.points = []; this.selectedA = new Set(); this.selectedB = new Set();
    this.inspected = null; this.hovered = null; this.screen = []; this.drag = null; this.query = '';
    this.observer = new ResizeObserver(() => this.resize()); this.observer.observe(this.canvas);
    this.bind(); this.load();
  }
  async load() {
    try {
      const response = await fetch('/api/embeddings');
      if (!response.ok) throw new Error('Could not load the trained embeddings.');
      this.data = await response.json();
      $('embedding-encoder').replaceChildren();
      this.data.spaces.forEach((space,i) => $('embedding-encoder').add(new Option(`Encoder seed ${space.seed}`,String(i))));
      this.useSpace(0); $('embedding-retry').hidden = true;
    } catch (error) {
      $('embedding-status').textContent = error.message;
      $('embedding-retry').hidden = false;
    }
  }
  useSpace(index) {
    this.space = this.data.spaces[index];
    const scale = Math.max(1e-12, ...this.space.points.flatMap(p => p.position.map(Math.abs)));
    this.points = this.space.points.map(p => ({...p, vector:p.position.map(v => v/scale), searchIndex:normalizeSearch(`${p.name} ${p.id} ${p.atc_codes}`)}));
    this.byId = new Map(this.points.map(p => [p.id,p])); this.inspected = null;
    $('embedding-method').textContent = `${this.space.dimensions}D → 3D · PCA · ${(this.space.retained_variance*100).toFixed(1)}% variance retained`;
    $('embedding-status').textContent = `${this.points.length} learned ingredient vectors · model ${this.data.model_id}. Proximity is not interaction severity.`;
    this.populateSearch(); this.reset(); this.inspect(null); this.renderLegend();
  }
  populateSearch() {
    const options = this.points.filter(p => matchesSearch(p.searchIndex,this.query));
    $('embedding-pick').replaceChildren(new Option(`Select an ingredient (${options.length} matches)`,''));
    for (const point of options) $('embedding-pick').add(new Option(point.name,point.id));
    if (this.inspected && options.some(p => p.id===this.inspected.id)) $('embedding-pick').value = this.inspected.id;
  }
  updateSelection(medicines) {
    this.selectedA = new Set((medicines[0]?.components || []).filter(c => c.supported).map(c => c.drug_id));
    this.selectedB = new Set((medicines[1]?.components || []).filter(c => c.supported).map(c => c.drug_id));
    const unresolved = medicines.filter(Boolean).flatMap(m => m.components).filter(c => !c.supported).length;
    $('embedding-selection').textContent = medicines.some(Boolean) ? `${this.selectedA.size+this.selectedB.size} selected ingredient mapping(s) highlighted${unresolved ? ` · ${unresolved} unresolved ingredient(s) not plotted` : ''}.` : 'Select medicines above to highlight their ingredients here.';
    this.draw();
  }
  resize() {
    const box = this.canvas.getBoundingClientRect();
    this.width = box.width; this.height = box.height;
    const ratio = Math.min(2,window.devicePixelRatio || 1);
    this.canvas.width = Math.round(box.width*ratio); this.canvas.height = Math.round(box.height*ratio);
    this.context.setTransform(ratio,0,0,ratio,0,0); this.draw();
  }
  reset() { this.camera = {yaw:.45,pitch:-.25,zoom:1,panX:0,panY:0}; this.draw(); }
  zoom(factor) { this.camera.zoom = Math.max(.4,Math.min(5,this.camera.zoom*factor)); this.draw(); }
  rotate(yaw,pitch=0) { this.camera.yaw+=yaw; this.camera.pitch=Math.max(-1.45,Math.min(1.45,this.camera.pitch+pitch)); this.draw(); }
  draw() {
    if (!this.width || !this.context) return;
    const ctx=this.context,w=this.width,h=this.height;
    ctx.clearRect(0,0,w,h);ctx.fillStyle='#102331';ctx.fillRect(0,0,w,h);
    const project = position => project3D(position,this.camera,w,h);
    const segment = (a,b,color) => {const p=project(a),q=project(b);ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();};
    ctx.lineWidth=1;
    for(let i=-4;i<=4;i++){const k=i/4;segment([-1,-1,k],[1,-1,k],'#25404c');segment([k,-1,-1],[k,-1,1],'#25404c');}
    [[1,0,0],[0,1,0],[0,0,1]].forEach((axis,i)=>{
      segment(axis.map(v=>-v*1.1),axis.map(v=>v*1.1),['#609d8e','#a294b5','#8da2bf'][i]);
      const end=project(axis.map(v=>v*1.17));ctx.fillStyle='#b9d0d7';ctx.font='11px system-ui';ctx.fillText(`PC${i+1} (${((this.space?.explained_variance_ratio[i]||0)*100).toFixed(1)}%)`,end.x+5,end.y);
    });
    this.screen=this.points.map(point=>({...project(point.vector),point,radius:3.3+Math.min(3,Math.log1p(point.degree)/2)})).sort((a,b)=>a.z-b.z);
    const positions=new Map(this.screen.map(p=>[p.point.id,p]));
    if(this.inspected && $('embedding-neighbors').checked){
      const a=positions.get(this.inspected.id);ctx.strokeStyle='#9fbdc360';ctx.setLineDash([3,4]);
      for(const n of this.inspected.neighbors){const b=positions.get(n.id);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}ctx.setLineDash([]);
    }
    for(const p of this.screen){
      const point=p.point,a=this.selectedA.has(point.id),b=this.selectedB.has(point.id),selected=a||b;
      const match=matchesSearch(point.searchIndex,this.query),active=point.id===this.inspected?.id || point.id===this.hovered?.id;
      const radius=p.radius*(selected||active ? 1.6:1),color=COLORS[point.group]||COLORS.Unclassified;
      ctx.globalAlpha=this.query&&!match&&!selected&&!active ? .12 : .65+(p.z+1)*.12;
      const gradient=ctx.createRadialGradient(p.x-radius*.3,p.y-radius*.3,.3,p.x,p.y,radius);
      gradient.addColorStop(0,'#f1fafc');gradient.addColorStop(.3,color);gradient.addColorStop(1,color);
      ctx.fillStyle=gradient;ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fill();
      if(selected||active){ctx.lineWidth=active?2.5:2;ctx.strokeStyle=a&&b?'#e7b1f6':a?'#ffc46b':b?'#6de3ef':'#fff';ctx.beginPath();ctx.arc(p.x,p.y,radius+3,0,Math.PI*2);ctx.stroke();}
      if(selected||active||(this.query && match)){
        ctx.globalAlpha=1;ctx.font='12px system-ui';const text=point.name.length>28?point.name.slice(0,26)+'…':point.name;
        const tw=ctx.measureText(text).width;ctx.fillStyle='#102331d9';ctx.fillRect(p.x+radius+5,p.y-10,tw+8,19);ctx.fillStyle='#e4f1f4';ctx.fillText(text,p.x+radius+9,p.y+4);
      }
      ctx.globalAlpha=1;
    }
  }
  inspect(point) {
    this.inspected=point;
    $('embedding-detail').replaceChildren(); $('embedding-nearest-list').replaceChildren();
    if(!point){$('embedding-detail').textContent='Click a point or select an ingredient to inspect its learned-space neighbors.';this.draw();return;}
    $('embedding-pick').value=point.id;
    const title=document.createElement('strong');title.textContent=point.name;
    const detail=document.createElement('p');detail.textContent=`${point.id} · ATC ${point.atc_codes||'unavailable'} · ${point.degree} training neighbors`;
    const pos=document.createElement('p');pos.textContent=`PCA position: ${point.position.map(v=>v.toFixed(3)).join(', ')}`;
    $('embedding-detail').append(title,detail,pos);
    for(const neighbor of point.neighbors){
      const li=document.createElement('li'),button=document.createElement('button');button.type='button';button.textContent=`${neighbor.name} · ${neighbor.distance.toFixed(3)}`;
      button.addEventListener('click',()=>this.inspect(this.byId.get(neighbor.id)));li.append(button);$('embedding-nearest-list').append(li);
    }
    this.draw();
  }
  renderLegend(){
    $('embedding-legend').replaceChildren();
    for(const group of [...new Set(this.points.map(p=>p.group))].sort()){
      const item=document.createElement('span');item.className=`atc-key atc-${Object.hasOwn(COLORS,group)?group:'Unclassified'}`;item.textContent=GROUP_NAMES[group]||group;$('embedding-legend').append(item);
    }
  }
  bind(){
    $('embedding-encoder').addEventListener('change',event=>this.useSpace(Number(event.target.value)));
    $('embedding-search').addEventListener('input',event=>{this.query=event.target.value;this.populateSearch();this.draw();});
    $('embedding-pick').addEventListener('change',event=>this.inspect(this.byId?.get(event.target.value)||null));
    $('embedding-neighbors').addEventListener('change',()=>this.draw());
    $('embedding-retry').addEventListener('click',()=>this.load());
    $('embedding-reset').addEventListener('click',()=>this.reset());
    $('embedding-zoom-in').addEventListener('click',()=>this.zoom(1.25));
    $('embedding-zoom-out').addEventListener('click',()=>this.zoom(1/1.25));
    $('embedding-left').addEventListener('click',()=>this.rotate(-.25));
    $('embedding-right').addEventListener('click',()=>this.rotate(.25));
    $('embedding-up').addEventListener('click',()=>this.rotate(0,.2));
    $('embedding-down').addEventListener('click',()=>this.rotate(0,-.2));
    this.canvas.addEventListener('wheel',event=>{event.preventDefault();this.zoom(event.deltaY<0?1.1:1/1.1);},{passive:false});
    this.canvas.addEventListener('pointerdown',event=>{if(event.button!==0)return;this.drag={x:event.clientX,y:event.clientY,moved:false};this.canvas.setPointerCapture(event.pointerId);});
    this.canvas.addEventListener('pointermove',event=>{
      if(this.drag){const dx=event.clientX-this.drag.x,dy=event.clientY-this.drag.y;this.drag.moved ||= Math.abs(dx)+Math.abs(dy)>2;this.drag.x=event.clientX;this.drag.y=event.clientY;
        if(event.shiftKey){this.camera.panX+=dx;this.camera.panY+=dy;this.draw();}else this.rotate(dx*.008,dy*.008);
      }else{const rect=this.canvas.getBoundingClientRect();const hit=pickPoint(this.screen,event.clientX-rect.left,event.clientY-rect.top);this.hovered=hit?.point||null;this.canvas.title=this.hovered?.name||'';this.draw();}
    });
    this.canvas.addEventListener('pointerup',event=>{
      if(this.drag&&!this.drag.moved){const rect=this.canvas.getBoundingClientRect();this.inspect(pickPoint(this.screen,event.clientX-rect.left,event.clientY-rect.top)?.point||null);}this.drag=null;
    });
    for(const event of ['pointercancel','lostpointercapture'])this.canvas.addEventListener(event,()=>{this.drag=null;});
    this.canvas.addEventListener('pointerleave',()=>{this.hovered=null;this.draw();});
    this.canvas.addEventListener('keydown',event=>{
      const keys={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]};
      if(keys[event.key]){event.preventDefault();this.rotate(...keys[event.key]);}
      else if(['+','=','-','0'].includes(event.key)){event.preventDefault();if(event.key==='0')this.reset();else this.zoom(event.key==='-'?1/1.2:1.2);}
    });
  }
}
