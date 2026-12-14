package dicves.jnnl.weight.impl;

import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;

/** He/Kaiming Uniform: U(-limit, limit), limit = sqrt(6 / fanIn). */
@WithSupport(model = "Claude Fable Latest", onlyEdited = true)
public final class HeUniform extends WeightInitializer {
    @WithSupport(model = "Claude Fable Latest", onlyEdited = true)
    @Override
    public void initialize(int inputDim, int outputDim, FMatrixRMaj w, FMatrixRMaj b) {
        InitSupport.checkShape(w, inputDim, outputDim);
        float limit = (float) Math.sqrt(6.0 / inputDim);
        InitSupport.fillUniform(random, w, -limit, limit);
        InitSupport.zero(b);
    }
}
