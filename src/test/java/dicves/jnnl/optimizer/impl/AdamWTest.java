package dicves.jnnl.optimizer.impl;

import dicves.jnnl.activation.Activation;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.impl.Dense;
import dicves.jnnl.layer.impl.GRU;
import dicves.jnnl.layer.impl.LSTM;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class AdamWTest {
  private static final float LR = 0.01f;
  private static final float DECAY = 0.1f;

  private static final float[] WEIGHTS = {1f, -2f, 0.5f, 4f};
  private static final float[] BIASES = {3f, -1f};
  private static final float[] WEIGHT_GRADS = {0.5f, -2f, 0f, 1.5f};
  private static final float[] BIAS_GRADS = {-0.25f, 1f};

  @Test
  void zeroGradientShrinksWeightsButNotBiases() {
    Dense layer = dense(new float[4], new float[2]);

    AdamW adamW = new AdamW(LR, DECAY);
    adamW.step(new Layer[]{layer});
    adamW.step(new Layer[]{layer});

    // при нулевом градиенте шаг Adam равен 0, остаётся только затухание
    float factor = (1f - LR * DECAY) * (1f - LR * DECAY);
    for (int i = 0; i < WEIGHTS.length; i++) {
      assertEquals(WEIGHTS[i] * factor, layer.parameters()[0].data[i], 1e-6f, "w[" + i + "]");
    }
    assertArrayEquals(BIASES, layer.parameters()[1].data);
  }

  @Test
  void decayIsAppliedToWeightsOutsideOfAdamStep() {
    Dense withAdam = dense(WEIGHT_GRADS, BIAS_GRADS);
    Dense withAdamW = dense(WEIGHT_GRADS, BIAS_GRADS);

    new Adam(LR).step(new Layer[]{withAdam});
    new AdamW(LR, DECAY).step(new Layer[]{withAdamW});

    // шаг Adam от самих весов не зависит, поэтому разница — ровно lr * decay * w,
    // каким бы ни был градиент (у третьего веса он нулевой)
    for (int i = 0; i < WEIGHTS.length; i++) {
      float expected = withAdam.parameters()[0].data[i] - LR * DECAY * WEIGHTS[i];
      assertEquals(expected, withAdamW.parameters()[0].data[i], 1e-6f, "w[" + i + "]");
    }
    assertArrayEquals(withAdam.parameters()[1].data, withAdamW.parameters()[1].data);
  }

  @Test
  void zeroWeightDecayIsPlainAdam() {
    Dense withAdam = dense(WEIGHT_GRADS, BIAS_GRADS);
    Dense withAdamW = dense(WEIGHT_GRADS, BIAS_GRADS);

    Adam adam = new Adam(LR);
    AdamW adamW = new AdamW(LR, 0f);
    for (int step = 0; step < 3; step++) {
      adam.step(new Layer[]{withAdam});
      adamW.step(new Layer[]{withAdamW});
    }

    assertArrayEquals(withAdam.parameters()[0].data, withAdamW.parameters()[0].data);
    assertArrayEquals(withAdam.parameters()[1].data, withAdamW.parameters()[1].data);
  }

  @Test
  void recurrentWeightsDecayEvenWithSingleInput() {
    // при одном входе W — одна строка, как у смещений: по форме их не отличить
    for (Layer layer : new Layer[]{new GRU(1, 2), new LSTM(1, 2)}) {
      String name = layer.getClass().getSimpleName();
      for (FMatrixRMaj param : layer.parameters()) {
        Arrays.fill(param.data, 1f);
      }

      AdamW adamW = new AdamW(LR, DECAY);
      adamW.init(new Layer[]{layer});
      adamW.step(new Layer[]{layer});

      // у обоих слоёв параметры идут как [W, U, смещения...]
      float decayed = 1f - LR * DECAY;
      FMatrixRMaj[] params = layer.parameters();
      for (int p = 0; p < params.length; p++) {
        for (float value : params[p].data) {
          assertEquals(p < 2 ? decayed : 1f, value, 1e-7f, name + " param " + p);
        }
      }
    }
  }

  @Test
  void rejectsInvalidWeightDecay() {
    assertThrows(IllegalArgumentException.class, () -> new AdamW(LR, -0.1f));
    assertThrows(IllegalArgumentException.class, () -> new AdamW(LR, Float.NaN));
    assertThrows(IllegalArgumentException.class, () -> new AdamW(LR, Float.POSITIVE_INFINITY));
    // 0.01 * 100 = 1: вес обнулился бы за один шаг
    assertThrows(IllegalArgumentException.class, () -> new AdamW(LR, 100f));

    assertEquals(0.01f, new AdamW(LR).weightDecay());
  }

  // Dense(2 in, 2 out): w = 2x2, b = 1x2
  private static Dense dense(float[] weightGrads, float[] biasGrads) {
    Dense layer = new Dense(2, 2, Activation.LINEAR);
    System.arraycopy(WEIGHTS, 0, layer.parameters()[0].data, 0, WEIGHTS.length);
    System.arraycopy(BIASES, 0, layer.parameters()[1].data, 0, BIASES.length);
    System.arraycopy(weightGrads, 0, layer.gradients()[0].data, 0, weightGrads.length);
    System.arraycopy(biasGrads, 0, layer.gradients()[1].data, 0, biasGrads.length);
    return layer;
  }
}
