import test from 'node:test';
import assert from 'node:assert/strict';
import {rotate3D, project3D, pickPoint} from '../webapp/gnn_static/embedding-math.mjs';
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
test('rotation preserves 3D distances and changes the view of depth',()=>{
  const v=[.4,.5,.8],rotated=rotate3D(v,.7,-.4);
  close(Math.hypot(...v),Math.hypot(...rotated));
  const camera={yaw:0,pitch:0,zoom:1,panX:0,panY:0};
  const front=project3D([.5,0,1],camera,600,400),back=project3D([.5,0,-1],camera,600,400);
  assert.ok(front.x>back.x);
  const turned=project3D([0,0,1],{...camera,yaw:Math.PI/2},600,400);
  assert.ok(turned.x>300);close(turned.z,0);
});
test('picking uses depth for overlapping points and rejects background',()=>{
  const far={x:10,y:10,z:-1,radius:4},near={x:10,y:10,z:1,radius:4};
  assert.equal(pickPoint([near,far],10,10),near);
  assert.equal(pickPoint([near,far],100,100),null);
});
