import com.comsol.model.*;

/** Resolve the S11 minimum on the same 5-mm geometry and mesh. */
public class NotchHorn {
    public static void main(String[] args) {
        Model m=HornFEM.build(.005,"8.2 8.3 8.4 8.5 8.6");
        m.study("study").run();
        var ev=m.result().numerical().create("feedcheck","Interp");
        ev.set("expr",new String[]{"freq","emw.S11","emw.Ey"});
        ev.setInterpolationCoordinates(new double[][]{{0.,0.},{0.,0.},{-.015,-.025}});
        double[][][] r=ev.getData(), v=ev.getImagData();
        for(int f=0;f<r[0].length;f++){
            System.out.println("RESPONSE frequency="+r[0][f][0]+" S11="+r[1][f][0]+","+v[1][f][0]
                +" guideEy="+Math.hypot(r[2][f][0],v[2][f][0])+" rearEy="+Math.hypot(r[2][f][1],v[2][f][1]));
        }
    }
}
