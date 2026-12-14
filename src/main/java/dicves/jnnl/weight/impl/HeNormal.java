package dicves.jnnl.weight.impl;

import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;

/** He/Kaiming Normal: N(0, std), std = sqrt(2 / fanIn). */
@WithSupport(model = "Claude Fable Latest", onlyEdited = true)
public final class HeNormal extends WeightInitializer {
    @WithSupport(model = "Claude Fable Latest", onlyEdited = true)
    @Override
    public void initialize(int inputDim, int outputDim, FMatrixRMaj w, FMatrixRMaj b) {
        InitSupport.checkShape(w, inputDim, outputDim);
        float std = (float) Math.sqrt(2.0 / inputDim);
        InitSupport.fillGaussian(random, w, std);
        InitSupport.zero(b);
    }
}
