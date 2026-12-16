package dicves.jnnl.layer.impl;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class SparseMultTest {
  private static final int ROWS = 9;
  private static final int INPUT = 20;
  // EJML выбирает алгоритм по числу столбцов (порог 15): проверяются обе ветки
  private static final int[] OUTPUTS = {4, 32};

  @Test
  void matchesEjmlOnOneHotRows() {
    Random random = new Random(1);
    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);
    for (int row = 0; row < ROWS; row++) {
      // токены повторяются: в dW на одну строку приходится несколько слагаемых
      x.data[row * INPUT + random.nextInt(5)] = 1f;
    }
    assertMatchesEjml(random, x);
  }

  @Test
  void matchesEjmlOnOneHotRowsWithPadding() {
    Random random = new Random(2);
    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);
    // последние строки остаются нулевыми, как пустые шаги в конце короткой последовательности
    for (int row = 0; row < ROWS - 4; row++) {
      x.data[row * INPUT + random.nextInt(INPUT)] = 1f;
    }
    assertMatchesEjml(random, x);
  }

  @Test
  void matchesEjmlOnDenseRows() {
    Random random = new Random(3);
    assertMatchesEjml(random, randomMatrix(random, ROWS, INPUT));
  }

  @Test
  void matchesEjmlOnPartlyZeroRows() {
    Random random = new Random(4);
    FMatrixRMaj x = randomMatrix(random, ROWS, INPUT);
    for (int i = 0; i < x.data.length; i++) {
      if (random.nextInt(3) != 0) x.data[i] = 0f;
    }
    assertMatchesEjml(random, x);
  }

  @Test
  void overwritesOldContentOfOutput() {
    Random random = new Random(5);
    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);
    FMatrixRMaj w = randomMatrix(random, INPUT, 32);
    FMatrixRMaj dZ = randomMatrix(random, ROWS, 32);

    FMatrixRMaj out = new FMatrixRMaj(ROWS, 32);
    FMatrixRMaj dW = new FMatrixRMaj(INPUT, 32);
    Arrays.fill(out.data, Float.NaN);
    Arrays.fill(dW.data, Float.NaN);

    // вход из одних нулей: от старого содержимого буферов ничего не должно остаться
    SparseMult.mult(x, w, out);
    SparseMult.multTransA(x, dZ, dW);

    assertArrayEquals(new float[ROWS * 32], out.data);
    assertArrayEquals(new float[INPUT * 32], dW.data);
  }

  @Test
  void reshapesOutput() {
    Random random = new Random(6);
    FMatrixRMaj x = randomMatrix(random, ROWS, INPUT);
    FMatrixRMaj w = randomMatrix(random, INPUT, 32);

    FMatrixRMaj out = new FMatrixRMaj(1, 1);
    SparseMult.mult(x, w, out);

    assertEquals(ROWS, out.numRows);
    assertEquals(32, out.numCols);
    assertArrayEquals(CommonOps_FDRM.mult(x, w, null).data, Arrays.copyOf(out.data, ROWS * 32), 0f);
  }

  @Test
  void rejectsMismatchedShapes() {
    FMatrixRMaj x = new FMatrixRMaj(ROWS, INPUT);

    assertThrows(IllegalArgumentException.class,
      () -> SparseMult.mult(x, new FMatrixRMaj(INPUT + 1, 4), new FMatrixRMaj(ROWS, 4)));
    assertThrows(IllegalArgumentException.class,
      () -> SparseMult.multTransA(x, new FMatrixRMaj(ROWS + 1, 4), new FMatrixRMaj(INPUT, 4)));
  }

  /**
   * Сравнение без допуска: порядок слагаемых тот же, что у EJML, так что совпасть
   * должны все биты. Допуск 0 нужен только затем, чтобы {@code -0.0} считался равным {@code 0.0}.
   */
  private static void assertMatchesEjml(Random random, FMatrixRMaj x) {
    for (int output : OUTPUTS) {
      FMatrixRMaj w = randomMatrix(random, INPUT, output);
      FMatrixRMaj dZ = randomMatrix(random, ROWS, output);

      FMatrixRMaj out = new FMatrixRMaj(ROWS, output);
      FMatrixRMaj dW = new FMatrixRMaj(INPUT, output);
      SparseMult.mult(x, w, out);
      SparseMult.multTransA(x, dZ, dW);

      assertArrayEquals(CommonOps_FDRM.mult(x, w, null).data, out.data, 0f, "mult, " + output + " columns");
      assertArrayEquals(CommonOps_FDRM.multTransA(x, dZ, null).data, dW.data, 0f, "multTransA, " + output + " columns");
    }
  }

  private static FMatrixRMaj randomMatrix(Random random, int rows, int cols) {
    FMatrixRMaj matrix = new FMatrixRMaj(rows, cols);
    for (int i = 0; i < matrix.data.length; i++) {
      matrix.data[i] = (float) random.nextGaussian();
    }
    return matrix;
  }
}
