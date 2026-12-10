import com.comsol.model.Model;

/** Time independent single-frequency studies on the same assembled horn geometry and mesh. */
public class TimeHorn {
    public static void main(String[] args) {
        Model model = HornFEM.build(.005, "8");
        for (int ghz = 8; ghz <= 12; ghz++) {
            model.study("study").feature("freq").set("plist", Integer.toString(ghz));
            if (ghz > 8) model.sol("sol1").clearSolution();
            long start = System.nanoTime();
            model.study("study").run();
            double seconds = (System.nanoTime() - start) * 1e-9;
            var check = model.result().numerical().create("check", "EvalGlobal");
            check.set("expr", "emw.S11");
            System.out.println("HORN_TIME " + ghz + " " + seconds + " " +
                check.getReal()[0][0] + " " + check.getImag()[0][0]);
            model.result().numerical().remove("check");
        }
    }
}
