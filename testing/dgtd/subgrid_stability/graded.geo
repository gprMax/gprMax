// A 6 mm vacuum box with short interior edges for local time stepping.
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 6, 6, 6};
outer() = Boundary{ Volume{1}; };
Physical Volume("free_space") = {1};
Physical Surface("yee") = {outer()};
Point(99) = {3, 3, 3};
Point(100) = {3.15, 3, 3};
Point(101) = {3, 3.45, 3};
Point{99, 100, 101} In Volume{1};
Mesh.MeshSizeMin = 1.8;
Mesh.MeshSizeMax = 1.8;
