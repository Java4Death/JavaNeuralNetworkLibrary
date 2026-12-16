package dicves.jnnl.activation;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class ActivationTest {
  private static final int ROWS = 3;
  private static final int COLS = 4;

  private static final float EPS = 1e-2f;
  private static final float TOLERANCE = 2e-3f;

  @Test
  void softmaxRowsAreProbabilityDistributions() {
    FMatrixRMaj z = new FMatrixRMaj(2, 3, true,
      1f, 2f, 3f,
      -1f, 0f, -1f);
    FMatrixRMaj a = new FMatrixRMaj(2, 3);

    Activation.SOFTMAX.forward(z, a);

    double e1 = Math.exp(1), e2 = Math.exp(2), e3 = Math.exp(3);
    assertEquals(e1 / (e1 + e2 + e3), a.get(0, 0), 1e-6);
    assertEquals(e2 / (e1 + e2 + e3), a.get(0, 1), 1e-6);
    assertEquals(e3 / (e1 + e2 + e3), a.get(0, 2), 1e-6);

    // каждая строка нормируется отдельно
    assertEquals(1f, a.get(1, 0) + a.get(1, 1) + a.get(1, 2), 1e-6f);
    assertEquals(a.get(1, 0), a.get(1, 2), 1e-7f);
    assertTrue(a.get(1, 1) > a.get(1, 0));
  }

  @Test
  void softmaxStaysFiniteOnHugeInputs() {
    FMatrixRMaj z = new FMatrixRMaj(2, 3, true,
      1000f, 1001f, 999f,
      -1000f, -1001f, -5000f);
    FMatrixRMaj a = new FMatrixRMaj(2, 3);

    Activation.SOFTMAX.forward(z, a);

    for (int row = 0; row < 2; row++) {
      float sum = 0f;
      for (int col = 0; col < 3; col++) {
        assertTrue(Float.isFinite(a.get(row, col)), "a[" + row + "][" + col + "] = " + a.get(row, col));
        sum += a.get(row, col);
      }
      assertEquals(1f, sum, 1e-6f);
    }
  }

  @Test
  void softmaxBackwardMatchesFiniteDifferences() {
    Random random = new Random(7);
    FMatrixRMaj z = randomMatrix(random);
    FMatrixRMaj coefficients = randomMatrix(random);
    FMatrixRMaj a = new FMatrixRMaj(ROWS, COLS);
    FMatrixRMaj dZ = new FMatrixRMaj(ROWS, COLS);

    Activation.SOFTMAX.forward(z, a);
    Activation.SOFTMAX.backward(z, a, coefficients, dZ);

    for (int i = 0; i < z.data.length; i++) {
      float original = z.data[i];
      z.data[i] = original + EPS;
      float plus = weightedSum(z, coefficients);
      z.data[i] = original - EPS;
      float minus = weightedSum(z, coefficients);
      z.data[i] = original;

      assertEquals((plus - minus) / (2 * EPS), dZ.data[i], TOLERANCE, "z[" + i + "]");
    }
  }

  @Test
  void softmaxHasNoElementwiseForm() {
    assertThrows(UnsupportedOperationException.class, () -> Activation.SOFTMAX.apply(1f));
    assertThrows(UnsupportedOperationException.class, () -> Activation.SOFTMAX.derivative(1f, 0.5f));
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void backwardIgnoresDataBeyondReshapedMatrix() {
    // после reshape вниз массив data остаётся длиннее матрицы
    FMatrixRMaj z = new FMatrixRMaj(4, 2);
    FMatrixRMaj a = new FMatrixRMaj(4, 2);
    z.reshape(1, 2);
    a.reshape(1, 2);
    z.data[0] = -1f;
    z.data[1] = 2f;

    FMatrixRMaj dA = new FMatrixRMaj(1, 2, true, 3f, 5f);
    FMatrixRMaj dZ = new FMatrixRMaj(1, 2);

    Activation.RELU.forward(z, a);
    Activation.RELU.backward(z, a, dA, dZ);

    assertEquals(0f, dZ.get(0, 0));
    assertEquals(5f, dZ.get(0, 1));
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void geluMatchesReferenceValues() {
    // x -> x * Φ(x), Φ взята из таблиц нормального распределения
    double[][] expected = {
      {0.0, 0.0},
      {0.5, 0.5 * 0.6914624613},
      {-0.5, -0.5 * 0.3085375387},
      {1.0, 0.8413447461},
      {-1.0, -0.1586552539},
      {2.0, 2.0 * 0.9772498681},
      {-2.0, -2.0 * 0.0227501319},
      {3.0, 3.0 * 0.9986501020},
      {-3.0, -3.0 * 0.0013498980},
    };

    for (double[] pair : expected) {
      assertEquals(pair[1], Activation.GELU.apply((float) pair[0]), 1e-6, "x = " + pair[0]);
    }
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void geluDerivativeMatchesFiniteDifferences() {
    assertEquals(0.5f, Activation.GELU.derivative(0f, 0f), 1e-6f);

    for (float x = -4f; x <= 4f; x += 0.25f) {
      float plus = Activation.GELU.apply(x + EPS);
      float minus = Activation.GELU.apply(x - EPS);
      float derivative = Activation.GELU.derivative(x, Activation.GELU.apply(x));

      assertEquals((plus - minus) / (2 * EPS), derivative, TOLERANCE, "x = " + x);
    }
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void geluSaturatesLikeReluOnHugeInputs() {
    // справа GELU совпадает с x, слева уходит в ноль — без NaN и бесконечностей
    assertEquals(50f, Activation.GELU.apply(50f), 1e-6f);
    assertEquals(0f, Activation.GELU.apply(-50f), 1e-12f);
    assertEquals(1f, Activation.GELU.derivative(50f, 50f), 1e-6f);
    assertEquals(0f, Activation.GELU.derivative(-50f, 0f), 1e-12f);

    assertEquals(1000f, Activation.GELU.apply(1000f), 1e-6f);
    assertEquals(0f, Activation.GELU.apply(-1000f), 1e-12f);
  }

  private static float weightedSum(FMatrixRMaj z, FMatrixRMaj coefficients) {
    FMatrixRMaj a = new FMatrixRMaj(ROWS, COLS);
    Activation.SOFTMAX.forward(z, a);

    double sum = 0;
    for (int i = 0; i < a.data.length; i++) {
      sum += (double) a.data[i] * coefficients.data[i];
    }
    return (float) sum;
  }

  private static FMatrixRMaj randomMatrix(Random random) {
    FMatrixRMaj matrix = new FMatrixRMaj(ROWS, COLS);
    for (int i = 0; i < matrix.data.length; i++) {
      matrix.data[i] = (float) random.nextGaussian();
    }
    return matrix;
  }
}
