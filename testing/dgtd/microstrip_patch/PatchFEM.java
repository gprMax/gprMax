import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.*;

/** Frequency-domain Nedelec reference. Geometry inputs are in mm. */
public class PatchFEM {
    static Properties input = new Properties();
    static double[] values(String key) {
        return Arrays.stream(input.getProperty(key).split(",")).mapToDouble(Double::parseDouble).toArray();
    }
    static double number(String key) {
        return values(key)[0];
    }
    static void box(GeomSequence g, String tag, double[] lo, double[] hi) {
        var v = g.create(tag, "Block");
        v.set("pos", lo);
        v.set("size", new double[] {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    }
    static void cylinder(GeomSequence g, String tag, double r, double z, double end) {
        double[] xy = values("feed_axis_xy");
        var v = g.create(tag, "Cylinder");
        v.set("r", r);
        v.set("h", end - z);
        v.set("pos", new double[] {xy[0], xy[1], z});
    }
    static void subtract(GeomSequence g, String name, String domain, String... solids) {
        var v = g.create(name, "Difference");
        v.selection("input").set(domain);
        v.selection("input2").set(solids);
        v.set("selresult", "on");
    }
    static void printFeedMesh(MeshSequence mesh, int portFace) {
        double[][] xyz = mesh.getVertex();
        int[][] triangles = mesh.getElem("tri");
        int[] faces = mesh.getElemEntity("tri");
        for (int i = 0; i < faces.length; ++i) {
            if (faces[i] != portFace) continue;
            StringJoiner row = new StringJoiner(",");
            for (int j = 0; j < 3; ++j) {
                int vertex = triangles[j][i];
                for (int axis = 0; axis < 3; ++axis) row.add(Double.toString(xyz[axis][vertex]));
            }
            System.out.println("FEED_TRIANGLE," + row);
        }
    }
    public static void main(String[] args) throws Exception {
        // GEOMETRY_FROM_JSON
        Model m = ModelUtil.create("patch");
        m.component().create("c", true);
        var c = m.component("c");
        var g = c.geom().create("g", 3);
        g.lengthUnit("mm");
        var air = g.create("air", "Sphere");
        air.set("r", 40);
        var outer = g.create("outer", "Sphere");
        outer.set("r", 52);
        var shell = g.create("shell", "Difference");
        shell.selection("input").set("outer");
        shell.selection("input2").set("air");
        shell.set("keepsubtract", true);
        shell.set("selresult", "on");
        double[] lo = values("board_min"), hi = values("board_max");
        box(g, "ground", new double[] {lo[0], lo[1], number("ground_bottom")}, new double[] {hi[0], hi[1], lo[2]});
        cylinder(g, "housing", number("housing_radius"), number("housing_bottom"), lo[2]);
        box(g, "patchmetal", values("patch_min"), values("patch_max"));
        box(g, "boardcut", lo, hi);
        subtract(g, "exterior", "air", "housing", "ground", "patchmetal", "boardcut");
        box(g, "board", lo, hi);
        cylinder(g, "pin", number("pin_radius"), lo[2], hi[2]);
        subtract(g, "substrate", "board", "pin");
        double z = number("port_z"), rb = number("bore_radius");
        cylinder(g, "bore", rb, z, lo[2]);
        cylinder(g, "core", number("pin_radius"), z, lo[2]);
        subtract(g, "guide", "bore", "core");
        g.run();
        var vac = c.material().create("vacuum", "Common");
        vac.selection().all();
        vac.propertyGroup("def").set("relpermittivity", "1");
        vac.propertyGroup("def").set("relpermeability", "1");
        vac.propertyGroup("def").set("electricconductivity", "0");
        var board = c.material().create("fr4", "Common");
        board.selection().named("g_substrate_dom");
        board.propertyGroup("def").set("relpermittivity", input.getProperty("relative_permittivity"));
        board.propertyGroup("def").set("relpermeability", "1");
        board.propertyGroup("def").set("electricconductivity", input.getProperty("conductivity_S_per_m"));
        var pml = c.coordSystem().create("pml", "PML");
        pml.selection().named("g_shell_dom");
        pml.set("ScalingType", "Spherical");
        var em = c.physics().create("emw", "ElectromagneticWaves", "g");
        em.prop("ShapeProperty").set("order_electricfield", "2");
        var face = c.selection().create("feed", "Box");
        face.set("entitydim", 2);
        face.set("condition", "inside");
        double[] centre = values("feed_axis_xy");
        face.set("xmin", centre[0] - rb - .01);
        face.set("xmax", centre[0] + rb + .01);
        face.set("ymin", centre[1] - rb - .01);
        face.set("ymax", centre[1] + rb + .01);
        face.set("zmin", z - .001);
        face.set("zmax", z + .001);
        if (face.entities(2).length != 1)
            throw new IllegalStateException("Expected one annular reference plane");
        var port = em.create("feed", "LumpedPort", 2);
        port.selection().named("feed");
        port.set("PortType", "Coaxial");
        port.set("PortExcitation", "on");
        port.set("Zref", input.getProperty("reference_ohm") + "[ohm]");
        em.create("ffd", "FarFieldDomain", 3).selection().named("g_exterior_dom");
        var mesh = c.mesh().create("mesh");
        mesh.automatic(false);
        mesh.create("ft", "FreeTet");
        mesh.feature("size").set("custom", "on");
        mesh.feature("size").set("hmax", 4.0);
        mesh.feature("size").set("hmin", .4);
        mesh.feature("size").set("hgrad", 1.35);
        mesh.run();
        printFeedMesh(mesh, face.entities(2)[0]);
        System.out.println("TETS " + mesh.getNumElem("tet"));
        m.study().create("study");
        var fr = m.study("study").create("freq", "Frequency");
        fr.set("plist", input.getProperty("frequencies_GHz").replace(',', ' '));
        fr.set("punit", "GHz");
        m.study("study").run();
        var ev = m.result().numerical().create("cuts", "Interp");
        ev.set("expr", new String[] {"freq", "emw.S11", "emw.Efarx", "emw.Efary", "emw.Efarz"});
        double[][] xyz = new double[3][74];
        for (int i = 0; i < 74; i++) {
            double t = Math.toRadians((i % 37) * 5), p = Math.toRadians(i / 37 * 90);
            xyz[0][i] = 34 * Math.sin(t) * Math.cos(p);
            xyz[1][i] = 34 * Math.sin(t) * Math.sin(p);
            xyz[2][i] = 34 * Math.cos(t);
        }
        ev.setInterpolationCoordinates(xyz);
        double[][][] re = ev.getData(), im = ev.getImagData();
        double[][] rows = new double[re[0].length * 74][11];
        for (int f = 0; f < re[0].length; f++)
            for (int i = 0; i < 74; i++) {
                double[] row = rows[f * 74 + i];
                row[0] = re[0][f][i];
                row[1] = (i % 37) * 5;
                row[2] = i / 37 * 90;
                for (int j = 1; j <= 4; j++) {
                    row[1 + 2 * j] = re[j][f][i];
                    row[2 + 2 * j] = im[j][f][i];
                }
            }
        for (double[] row : rows) {
            StringJoiner out = new StringJoiner(",");
            for (double value : row) out.add(Double.toString(value));
            System.out.println("PATCH_SAMPLE," + out);
        }
    }
}
