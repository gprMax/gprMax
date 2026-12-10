// CAD units are millimetres. The sphere is a hole in the electromagnetic domain.
SetFactory("OpenCASCADE");
Box(1) = {36,36,36,90,90,90};
Sphere(2) = {81,81,81,16};
air() = BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; };
wall() = Surface In BoundingBox{64.999,64.999,64.999,97.001,97.001,97.001};
outer() = Boundary{ Volume{air()}; };
Physical Volume("free_space") = {air()};
Physical Surface("pec") = {outer()};
Field[1] = Distance;
Field[1].SurfacesList = {wall()};
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = h/2;
Field[2].SizeMax = h;
Field[2].DistMin = 0;
Field[2].DistMax = 16;
Background Field = 2;
Mesh.MeshSizeMax = h;
