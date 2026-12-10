import com.comsol.model.*;
import com.comsol.model.util.*;

/** Export a saved solution without rerunning the frequency sweep. */
public class ExportHorn {
    public static void main(String[] args) {
        try {
            Model m=ModelUtil.load("Horn","fem_Horn.mph");
            if(m.result().numerical().tags().length>0) {
                for(String tag:m.result().numerical().tags()) {
                    if(tag.equals("probe")) m.result().numerical().remove(tag);
                }
            }
            HornFEM.export(m);
        } catch(Throwable ex) {ex.printStackTrace(); throw new IllegalStateException(ex);}
    }
}
