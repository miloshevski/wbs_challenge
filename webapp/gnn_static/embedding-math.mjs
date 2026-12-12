export function rotate3D([x,y,z], yaw, pitch) {
  const u = x*Math.cos(yaw) + z*Math.sin(yaw);
  const v = -x*Math.sin(yaw) + z*Math.cos(yaw);
  return [u, y*Math.cos(pitch)-v*Math.sin(pitch), y*Math.sin(pitch)+v*Math.cos(pitch)];
}
export function project3D(position, camera, width, height) {
  const [x,y,z] = rotate3D(position, camera.yaw, camera.pitch);
  const perspective = Math.min(width,height) * 1.2 * camera.zoom / (3.5-z);
  return {x:width/2 + x*perspective + camera.panX, y:height/2 - y*perspective + camera.panY, z, perspective};
}
export function pickPoint(points, x, y) {
  return points.filter(p => Math.hypot(p.x-x,p.y-y) <= Math.max(9,p.radius+4))
    .sort((a,b) => b.z-a.z)[0] || null;
}
