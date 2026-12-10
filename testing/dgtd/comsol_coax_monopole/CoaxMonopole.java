import com.comsol.model.*;
import com.comsol.model.physics.*;
import com.comsol.model.util.*;

/** Frequency-domain antenna reference in SI; PEC is the natural exterior wall. */
public class CoaxMonopole {
    static void cyl(GeomSequence g,String name,double r,double z,double end) {
        var o=g.create(name,"Cylinder"); o.set("r",r); o.set("h",end-z); o.set("pos",new double[]{0,0,z});
    }
    static void difference(GeomSequence g,String name,String left,String... right) {
        var o=g.create(name,"Difference"); o.selection("input").set(left); o.selection("input2").set(right);
        o.set("selresult","on");
    }
    public static void main(String[] args) throws Exception {
        Model m=ModelUtil.create("monopole"); m.component().create("c",true);
        var c=m.component("c"); var g=c.geom().create("g",3);
        var ball=g.create("air","Sphere"); ball.set("r",.040);
        var shell=g.create("outer","Sphere"); shell.set("r",.052);
        var cut=g.create("shell","Difference"); cut.selection("input").set("outer");
        cut.selection("input2").set("air"); cut.set("keepsubtract",true); cut.set("selresult","on");
        cyl(g,"housing",.007,-.015,0); cyl(g,"ground",.014,-.001,0); cyl(g,"pin",.002,0,.012);
        difference(g,"exterior","air","housing","ground","pin");
        cyl(g,"bore",.0046,-.006,0); cyl(g,"core",.002,-.006,0);
        difference(g,"guide","bore","core"); g.run();
        var air=c.material().create("vacuum","Common"); air.selection().all();
        for(String key:new String[]{"relpermittivity","relpermeability"}) air.propertyGroup("def").set(key,"1");
        air.propertyGroup("def").set("electricconductivity","0");
        var pml=c.coordSystem().create("pml","PML");
        pml.selection().named("g_shell_dom"); pml.set("ScalingType","Spherical");
        var em=c.physics().create("emw","ElectromagneticWaves","g");
        em.prop("ShapeProperty").set("order_electricfield","2");
        var face=c.selection().create("feed","Box");
        face.set("entitydim",2); face.set("condition","inside");
        face.set("xmin",-.0047); face.set("xmax",.0047); face.set("ymin",-.0047); face.set("ymax",.0047);
        face.set("zmin",-.006001); face.set("zmax",-.005999);
        if(face.entities(2).length!=1) throw new IllegalStateException("Expected one annular port face");
        var port=em.create("feed","LumpedPort",2); port.selection().named("feed");
        port.set("PortType","Coaxial"); port.set("PortExcitation","on");
        port.set("Zref","49.94[ohm]");
        em.create("ffd","FarFieldDomain",3).selection().named("g_exterior_dom");
        var mesh=c.mesh().create("mesh"); mesh.automatic(false); mesh.create("ft","FreeTet");
        mesh.feature("size").set("custom","on"); mesh.feature("size").set("hmax",.004);
        mesh.feature("size").set("hmin",.00045); mesh.feature("size").set("hgrad",1.35);
        mesh.run(); System.out.println("TETS "+mesh.getNumElem("tet"));
        m.study().create("study"); var fr=m.study("study").create("freq","Frequency");
        fr.set("plist","range(3,0.5,6)"); fr.set("punit","GHz"); m.study("study").run();
        export(m);
    }
    static void export(Model m) {
        var ev=m.result().numerical().create("cut","Interp");
        ev.set("expr",new String[]{"freq","emw.S11","emw.Efarx","emw.Efary","emw.Efarz"});
        double[][] xyz=new double[3][37];
        for(int i=0;i<=36;i++){double t=Math.toRadians(i*5);xyz[0][i]=.03*Math.sin(t);xyz[2][i]=.03*Math.cos(t);}
        ev.setInterpolationCoordinates(xyz); double[][][] re=ev.getData(),im=ev.getImagData();
        double[][] rows=new double[re[0].length*37][10];
        for(int f=0;f<re[0].length;f++)for(int i=0;i<37;i++){
            double[] row=rows[f*37+i]; row[0]=re[0][f][i]; row[1]=5*i;
            for(int j=1;j<5;j++){row[2*j]=re[j][f][i]; row[2*j+1]=im[j][f][i];}
        }
        var tab=m.result().table().create("out","Table"); tab.setTableData(rows);
        tab.setColumnHeaders(new String[]{"Hz","theta_deg","S11_re","S11_im","Ex_re","Ex_im","Ey_re","Ey_im","Ez_re","Ez_im"});
        tab.save("monopole_cut.csv");
    }
}
