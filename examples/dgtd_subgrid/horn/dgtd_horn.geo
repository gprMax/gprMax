// Pyramidal PEC horn, metres. Successive rings share edges with the air mesh.
// The aperture is an ordinary internal interface. The feed can be driven on
// its guide side while its exterior side remains a PEC back wall.
// Optional offset for placement in a positive-coordinate Yee parent.
If (!Exists(offset))
  offset = 0;
EndIf
Macro Ring
  bx[] = {-a,a,a,-a}; by[] = {-b,-b,b,b};
  For i In {0:3}
    pt[i] = newp; Point(pt[i]) = {bx[i]+offset,by[i]+offset,z+offset};
  EndFor
  For i In {0:3}
    edge[i] = newl; Line(edge[i]) = {pt[i],pt[(i+1)%4]};
  EndFor
  loop = newll; Curve Loop(loop) = {edge[]};
  cap = news; Plane Surface(cap) = {loop};
Return
Macro Sides
  For i In {0:3}
    strut[i] = newl; Line(strut[i]) = {oldpt[i],pt[i]};
  EndFor
  For i In {0:3}
    loop = newll;
    Curve Loop(loop) = {oldedge[i],strut[(i+1)%4],-edge[i],-strut[i]};
    side[i] = news; Plane Surface(side[i]) = {loop};
  EndFor
Return
a=0.01143; b=0.00508; z=-0.020;
Call Ring;
feed=cap; oldpt[]=pt[]; oldedge[]=edge[];
z=-0.008;
Call Ring;
Call Sides;
throat=cap; guide[]=side[];
oldpt[]=pt[]; oldedge[]=edge[];
a=0.021; b=0.016; z=0.022;
Call Ring;
Call Sides;
mouth=cap; flare[]=side[];
s=newsl; Surface Loop(s)={-feed,guide[],throat};
vGuide=newv; Volume(vGuide)={s};
s=newsl; Surface Loop(s)={-throat,flare[],mouth};
vHorn=newv; Volume(vHorn)={s};
inner=newsl; Surface Loop(inner)={-feed,guide[],flare[],mouth};
// Match the six NTFF rectangles in dgtd_horn.py with paired interior faces.
a=0.026; b=0.021; z=-0.025;
Call Ring;
obsBase=cap; oldpt[]=pt[]; oldedge[]=edge[];
z=0.028;
Call Ring;
Call Sides;
obsLoop=newsl; Surface Loop(obsLoop)={-obsBase,side[],cap};
obsVolume=newv; Volume(obsVolume)={obsLoop,inner};
inner=obsLoop;
airVolumes[] = {obsVolume};
interfaces[] = {mouth,throat,obsBase,side[],cap};
If (offset == 0)
  // Keep the radiation traces and outer PML in separate elements.
  a=0.029; b=0.025; z=-0.027;
  Call Ring;
  bufferBase=cap; oldpt[]=pt[]; oldedge[]=edge[];
  z=0.031;
  Call Ring;
  Call Sides;
  bufferLoop=newsl; Surface Loop(bufferLoop)={-bufferBase,side[],cap};
  bufferVolume=newv; Volume(bufferVolume)={bufferLoop,inner};
  inner=bufferLoop;
  airVolumes[] += {bufferVolume};
  interfaces[] += {bufferBase,side[],cap};
EndIf
a=0.044; b=0.040; z=-0.042;
Call Ring;
base=cap; oldpt[]=pt[]; oldedge[]=edge[];
z=0.046;
Call Ring;
Call Sides;
outer=newsl; Surface Loop(outer)={-base,side[],cap};
vAir=newv; Volume(vAir)={outer,inner};
Physical Volume("free_space")={vGuide,vHorn,vAir,airVolumes[]};
Physical Surface("feed")={feed};
Physical Surface("pec")={guide[],flare[]};
Physical Surface("outer")={base,side[],cap};
Physical Surface("interface")={interfaces[]};
