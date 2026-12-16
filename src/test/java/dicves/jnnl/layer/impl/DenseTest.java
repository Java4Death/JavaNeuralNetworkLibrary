package dicves.jnnl.layer.impl;

import dicves.jnnl.activation.Activation;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class DenseTest {
  private static final int INPUT = 3;
  private static final int HIDDEN = 2;
  private static final int ROWS = 4;

  private static final float EPS = 1e-2f;
  private static final float TOLERANCE = 3e-3f;

  @Test
  void gradientsOfMeanLossMatchFiniteDifferences() {
    Random random = new Random(7);
    Dense dense = new Dense(INPUT, HIDDEN, Activation.TANH);
    for (FMatrixRMaj param : dense.parameters()) fillRandom(random, param);
    dense.initTrainingBuffers(ROWS, 1);

    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);
    FMatrixRMaj y = new FMatrixRMaj(ROWS, HIDDEN);
    fillRandom(random, x);
    fillRandom(random, y);

    FMatrixRMaj dA = new FMatrixRMaj(ROWS, HIDDEN);
    Loss.MSE.gradient(dense.forward(x), y, dA);
    float[] dX = dense.backward(dA).data.clone();
    float[][] grads = Arrays.stream(dense.gradients()).map(g -> g.data.clone()).toArray(float[][]::new);

    // градиенты параметров — производные самого loss, без лишнего деления на батч
    FMatrixRMaj[] params = dense.parameters();
    for (int p = 0; p < params.length; p++) {
      float[] data = params[p].data;
      for (int i = 0; i < data.length; i++) {
        assertEquals(numericGradient(data, i, dense, x, y), grads[p][i], TOLERANCE, "param " + p + "[" + i + "]");
      }
    }

    for (int i = 0; i < x.data.length; i++) {
      assertEquals(numericGradient(x.data, i, dense, x, y), dX[i], TOLERANCE, "x[" + i + "]");
    }
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  @Test
  void backwardWithoutInputGradientKeepsParameterGradients() {
    Random random = new Random(19);
    Dense dense = new Dense(INPUT, HIDDEN, Activation.TANH);
    for (FMatrixRMaj param : dense.parameters()) fillRandom(random, param);
    dense.initTrainingBuffers(ROWS, 1);

    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);
    FMatrixRMaj dA = new FMatrixRMaj(ROWS, HIDDEN);
    fillRandom(random, x);
    fillRandom(random, dA);

    dense.forward(x);
    assertNotNull(dense.backward(dA));
    float[][] expected = Arrays.stream(dense.gradients()).map(g -> g.data.clone()).toArray(float[][]::new);

    // мусор в буферах: совпасть со старыми значениями градиенты могут, только если их пересчитали
    for (FMatrixRMaj grad : dense.gradients()) Arrays.fill(grad.data, Float.NaN);

    dense.setInputGradientRequired(false);
    dense.forward(x);
    assertNull(dense.backward(dA));

    FMatrixRMaj[] grads = dense.gradients();
    for (int p = 0; p < grads.length; p++) {
      assertArrayEquals(expected[p], grads[p].data, "param " + p);
    }
  }

  private static float numericGradient(float[] data, int index, Dense dense, FMatrixRMaj x, FMatrixRMaj y) {
    float original = data[index];
    data[index] = original + EPS;
    float plus = Loss.MSE.compute(dense.forward(x), y);
    data[index] = original - EPS;
    float minus = Loss.MSE.compute(dense.forward(x), y);
    data[index] = original;
    return (plus - minus) / (2 * EPS);
  }

  private static void fillRandom(Random random, FMatrixRMaj matrix) {
    for (int i = 0; i < matrix.data.length; i++) {
      matrix.data[i] = (float) random.nextGaussian() * 0.5f;
    }
  }
}
