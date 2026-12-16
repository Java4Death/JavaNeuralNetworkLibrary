package dicves.jnnl.layer.impl;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.data.Tensor;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.layer.LayerType;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.impl.Adam;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.XavierNormal;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import java.util.Arrays;
import java.util.Random;
import java.util.function.Supplier;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Общие тесты рекуррентных слоёв: каждый выполняется и для GRU, и для LSTM.
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class RecurrentLayerTest {
  private static final int INPUT = 3;
  private static final int HIDDEN = 4;
  private static final int BATCH = 2;
  private static final int STEPS = 5;
  private static final int ROWS = BATCH * STEPS;
  private static final boolean[] ALL_ROWS = {true, true};

  private static final float EPS = 1e-2f;
  private static final float TOLERANCE = 3e-3f;

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void gradientsMatchFiniteDifferences(LayerType type) {
    Random random = new Random(7);
    Layer layer = newLayer(type, random);
    layer.initTrainingBuffers(BATCH, STEPS);

    FMatrixRMaj x = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj coefficients = randomMatrix(random, ROWS, HIDDEN);

    lossFromZeroState(layer, x, coefficients);
    float[] dX = layer.backward(coefficients).data.clone();
    float[][] grads = gradientsOf(layer);

    FMatrixRMaj[] params = layer.parameters();
    for (int p = 0; p < params.length; p++) {
      float[] data = params[p].data;
      for (int i = 0; i < data.length; i++) {
        float numeric = numericGradient(data, i, () -> lossFromZeroState(layer, x, coefficients));
        assertEquals(numeric, grads[p][i], TOLERANCE, "param " + p + "[" + i + "]");
      }
    }

    for (int i = 0; i < x.data.length; i++) {
      float numeric = numericGradient(x.data, i, () -> lossFromZeroState(layer, x, coefficients));
      assertEquals(numeric, dX[i], TOLERANCE, "x[" + i + "]");
    }
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void backwardWithoutInputGradientKeepsParameterGradients(LayerType type) {
    Random random = new Random(19);
    Layer layer = newLayer(type, random);
    layer.initTrainingBuffers(BATCH, STEPS);

    FMatrixRMaj x = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj coefficients = randomMatrix(random, ROWS, HIDDEN);

    lossFromZeroState(layer, x, coefficients);
    assertNotNull(layer.backward(coefficients));
    float[][] expected = gradientsOf(layer);

    // мусор в буферах: совпасть со старыми значениями градиенты могут, только если их пересчитали
    for (FMatrixRMaj grad : layer.gradients()) Arrays.fill(grad.data, Float.NaN);

    layer.setInputGradientRequired(false);
    lossFromZeroState(layer, x, coefficients);
    assertNull(layer.backward(coefficients));

    FMatrixRMaj[] grads = layer.gradients();
    for (int p = 0; p < grads.length; p++) {
      assertArrayEquals(expected[p], grads[p].data, "param " + p);
    }
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void backwardUsesStateCarriedFromPreviousBatch(LayerType type) {
    Random random = new Random(11);
    Layer layer = newLayer(type, random);
    layer.initTrainingBuffers(BATCH, STEPS);

    FMatrixRMaj first = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj second = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj coefficients = randomMatrix(random, ROWS, HIDDEN);

    lossAfterCarry(layer, first, second, coefficients);
    float[] dX = layer.backward(coefficients).data.clone();
    float[][] grads = gradientsOf(layer);

    for (int i = 0; i < second.data.length; i++) {
      float numeric = numericGradient(second.data, i, () -> lossAfterCarry(layer, first, second, coefficients));
      assertEquals(numeric, dX[i], TOLERANCE, "x[" + i + "]");
    }

    // Через границу батча градиент не идёт: состояние из первого батча для второго —
    // константа. Поэтому параметр сдвигается только на время второго прохода.
    FMatrixRMaj[] params = layer.parameters();
    for (int p = 0; p < params.length; p++) {
      float[] data = params[p].data;
      for (int i = 0; i < data.length; i++) {
        float original = data[i];
        float plus = lossAfterFrozenCarry(layer, first, second, coefficients, data, i, original + EPS);
        float minus = lossAfterFrozenCarry(layer, first, second, coefficients, data, i, original - EPS);
        assertEquals((plus - minus) / (2 * EPS), grads[p][i], TOLERANCE, "param " + p + "[" + i + "]");
      }
    }
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void resetTrainingStateClearsOnlyMarkedRows(LayerType type) {
    Random random = new Random(13);
    Layer layer = newLayer(type, random);
    layer.initTrainingBuffers(BATCH, STEPS);

    FMatrixRMaj first = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj second = randomMatrix(random, ROWS, INPUT);

    layer.resetTrainingState(ALL_ROWS);
    float[] fromZero = layer.forward(second).data.clone();

    layer.resetTrainingState(ALL_ROWS);
    layer.forward(first);
    layer.resetTrainingState(new boolean[]{true, false});
    float[] mixed = layer.forward(second).data;

    int sampleSize = STEPS * HIDDEN;
    // первый семпл начал заново, второй продолжил с состояния первого батча
    assertArrayEquals(Arrays.copyOf(fromZero, sampleSize), Arrays.copyOf(mixed, sampleSize), 1e-6f);
    assertFalse(Arrays.equals(
      Arrays.copyOfRange(fromZero, sampleSize, 2 * sampleSize),
      Arrays.copyOfRange(mixed, sampleSize, 2 * sampleSize)));
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void chunksAndStepwisePredictMatchFullSequence(LayerType type) {
    Random random = new Random(3);
    Layer layer = newLayer(type, random);
    int steps = 8;
    FMatrixRMaj x = randomMatrix(random, steps, INPUT);

    layer.initTrainingBuffers(1, steps);
    float[] full = layer.forward(x).data.clone();

    // два куска с переносом состояния
    layer.initTrainingBuffers(1, steps / 2);
    float[] chunked = new float[full.length];
    for (int chunk = 0; chunk < 2; chunk++) {
      FMatrixRMaj part = new FMatrixRMaj(steps / 2, INPUT);
      System.arraycopy(x.data, chunk * part.data.length, part.data, 0, part.data.length);
      float[] out = layer.forward(part).data;
      System.arraycopy(out, 0, chunked, chunk * out.length, out.length);
    }
    assertArrayEquals(full, chunked, 1e-6f);

    // predict всей последовательности одним вызовом
    assertArrayEquals(full, Arrays.copyOf(layer.predict(x, steps).data, full.length), 1e-6f);

    // predict по одному шагу: состояние переходит между вызовами
    layer.resetState();
    for (int step = 0; step < steps; step++) {
      FMatrixRMaj row = new FMatrixRMaj(1, INPUT);
      System.arraycopy(x.data, step * INPUT, row.data, 0, INPUT);
      float[] out = layer.predict(row, 1).data;
      for (int j = 0; j < HIDDEN; j++) {
        assertEquals(full[step * HIDDEN + j], out[j], 1e-6f, "step " + step);
      }
    }

    // без сброса состояние продолжает катиться, со сбросом — повторяет начало
    assertNotEquals(full[0], layer.predict(x, steps).data[0], 1e-6f);
    layer.resetState();
    assertEquals(full[0], layer.predict(x, steps).data[0], 1e-6f);
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void predictKeepsSamplesIndependent(LayerType type) {
    Random random = new Random(17);
    Layer layer = newLayer(type, random);
    int steps = 6;
    int size = steps * HIDDEN;
    FMatrixRMaj a = randomMatrix(random, steps, INPUT);
    FMatrixRMaj b = randomMatrix(random, steps, INPUT);

    float[] outA = Arrays.copyOf(layer.predict(a, steps).data, size);
    layer.resetState();
    float[] outB = Arrays.copyOf(layer.predict(b, steps).data, size);

    // число семплов изменилось — состояние начинается с нуля без resetState()
    FMatrixRMaj both = new FMatrixRMaj(2 * steps, INPUT);
    System.arraycopy(a.data, 0, both.data, 0, a.data.length);
    System.arraycopy(b.data, 0, both.data, a.data.length, b.data.length);
    float[] out = layer.predict(both, steps).data;

    assertArrayEquals(outA, Arrays.copyOf(out, size), 1e-6f);
    assertArrayEquals(outB, Arrays.copyOfRange(out, size, 2 * size), 1e-6f);
  }

  @ParameterizedTest
  @EnumSource(names = {"GRU", "LSTM"})
  void learnsDelayedInputAcrossTbpttChunks(LayerType type) {
    int delay = 2;
    Schema inSchema = Schema.of("x");
    Schema outSchema = Schema.of("y");

    NN nn = NN.create().seed(42)
      .inputSchema(inSchema)
      .outputSchema(outSchema)
      .layer(new LayerConfig(type, 8, null))
      .layer(LayerConfig.dense(1, Activation.LINEAR))
      .weightInitializer(new XavierNormal())
      .build();

    Random random = new Random(5);
    DataSet dataSet = new DataSet(inSchema, outSchema);
    for (int i = 0; i < 8; i++) {
      float[][] inputs = randomBits(random, 64);
      dataSet.addSequence(inputs, delayed(inputs, delay));
    }

    // Ответ в начале куска зависит от входов предыдущего куска, поэтому без
    // переноса состояния ошибка не опустится ниже 0.25 * delay / 16 ~ 0.03
    TrainingConfig config = TrainingConfig.create()
      .epochs(300)
      .batchSize(4)
      .tbpttSteps(16)
      .loss(Loss.MSE)
      .optimizer(new Adam(0.01f))
      .build();

    TrainingResult result = nn.train(dataSet, config).start();
    assertTrue(result.finalLoss() < 0.01f, type + " did not learn the delay, loss=" + result.finalLoss());

    float[][] inputs = randomBits(random, 100);
    float[][] expected = delayed(inputs, delay);
    float[] stepwise = new float[inputs.length];

    nn.resetState();
    float error = 0f;
    for (int step = 0; step < inputs.length; step++) {
      stepwise[step] = nn.predict(Tensor.withSchema(inSchema).addSample(inputs[step])).get(0);
      error += Math.abs(stepwise[step] - expected[step][0]);
    }
    assertTrue(error / inputs.length < 0.1f, "rolling predict error=" + error / inputs.length);

    // вся последовательность одним вызовом даёт те же ответы, что и по одному шагу
    nn.resetState();
    Tensor sequence = Tensor.withSchema(inSchema);
    for (float[] input : inputs) sequence.addStep(input);
    Tensor out = nn.predict(sequence.finishSample());

    assertEquals(inputs.length, out.stepCount());
    for (int step = 0; step < inputs.length; step++) {
      assertEquals(stepwise[step], out.get(0, step, 0), 1e-5f, "step " + step);
    }
  }

  @Test
  void lstmInitializerSetsForgetGateBiasToOne() {
    LSTM lstm = new LSTM(INPUT, HIDDEN);
    XavierNormal initializer = new XavierNormal();
    initializer.setSeed(1);
    lstm.initialize(initializer);

    FMatrixRMaj[] params = lstm.parameters();
    assertEquals(3, params.length);
    assertEquals(INPUT * 4 * HIDDEN + HIDDEN * 4 * HIDDEN + 4 * HIDDEN, lstm.parameterCount());
    assertTrue(maxAbs(params[0].data) > 0f, "W is not initialized");
    assertTrue(maxAbs(params[1].data) > 0f, "U is not initialized");

    // гейты в b идут как [i | f | g | o]
    float[] bias = params[2].data;
    for (int j = 0; j < 4 * HIDDEN; j++) {
      boolean forget = j >= HIDDEN && j < 2 * HIDDEN;
      assertEquals(forget ? 1f : 0f, bias[j], "b[" + j + "]");
    }

    assertArrayEquals(new boolean[]{true, true, false}, lstm.decayMask());
  }

  private static Layer newLayer(LayerType type, Random random) {
    Layer layer = switch (type) {
      case GRU -> new GRU(INPUT, HIDDEN);
      case LSTM -> new LSTM(INPUT, HIDDEN);
      case DENSE -> throw new IllegalArgumentException("Dense is not a recurrent layer");
    };
    for (FMatrixRMaj param : layer.parameters()) {
      for (int i = 0; i < param.data.length; i++) {
        param.data[i] = (float) random.nextGaussian() * 0.5f;
      }
    }
    return layer;
  }

  private static float[][] gradientsOf(Layer layer) {
    return Arrays.stream(layer.gradients()).map(g -> g.data.clone()).toArray(float[][]::new);
  }

  private static float lossFromZeroState(Layer layer, FMatrixRMaj x, FMatrixRMaj coefficients) {
    layer.resetTrainingState(ALL_ROWS);
    return weightedSum(layer.forward(x), coefficients);
  }

  private static float lossAfterCarry(Layer layer, FMatrixRMaj first, FMatrixRMaj second, FMatrixRMaj coefficients) {
    layer.resetTrainingState(ALL_ROWS);
    layer.forward(first);
    return weightedSum(layer.forward(second), coefficients);
  }

  /**
   * Первый батч считается с исходными параметрами, второй — с {@code data[index] = value}.
   */
  private static float lossAfterFrozenCarry(
    Layer layer, FMatrixRMaj first, FMatrixRMaj second, FMatrixRMaj coefficients,
    float[] data, int index, float value
  ) {
    layer.resetTrainingState(ALL_ROWS);
    layer.forward(first);

    float original = data[index];
    data[index] = value;
    float loss = weightedSum(layer.forward(second), coefficients);
    data[index] = original;
    return loss;
  }

  private static float weightedSum(FMatrixRMaj out, FMatrixRMaj coefficients) {
    double sum = 0;
    for (int i = 0; i < coefficients.data.length; i++) {
      sum += (double) out.data[i] * coefficients.data[i];
    }
    return (float) sum;
  }

  private static float numericGradient(float[] data, int index, Supplier<Float> loss) {
    float original = data[index];
    data[index] = original + EPS;
    float plus = loss.get();
    data[index] = original - EPS;
    float minus = loss.get();
    data[index] = original;
    return (plus - minus) / (2 * EPS);
  }

  private static float maxAbs(float[] data) {
    float max = 0f;
    for (float value : data) max = Math.max(max, Math.abs(value));
    return max;
  }

  private static FMatrixRMaj randomMatrix(Random random, int rows, int cols) {
    FMatrixRMaj matrix = new FMatrixRMaj(rows, cols);
    for (int i = 0; i < matrix.data.length; i++) {
      matrix.data[i] = (float) random.nextGaussian();
    }
    return matrix;
  }

  private static float[][] randomBits(Random random, int steps) {
    float[][] bits = new float[steps][1];
    for (int step = 0; step < steps; step++) bits[step][0] = random.nextBoolean() ? 1f : 0f;
    return bits;
  }

  private static float[][] delayed(float[][] inputs, int delay) {
    float[][] targets = new float[inputs.length][1];
    for (int step = delay; step < inputs.length; step++) targets[step][0] = inputs[step - delay][0];
    return targets;
  }
}
