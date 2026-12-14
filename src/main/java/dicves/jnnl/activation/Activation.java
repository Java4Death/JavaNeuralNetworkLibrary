package dicves.jnnl.activation;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

// created by github.com/dicves-recode
// 2026 29 нояб.
public enum Activation {
  LINEAR {
    @Override
    public float apply(float x) {
      return x;
    }

    @Override
    public float derivative(float z, float a) {
      return 1.0f;
    }
  },

  SIGMOID {
    @Override
    public float apply(float x) {
      return 1.0f / (1.0f + (float) Math.exp(-x));
    }

    @Override
    public float derivative(float z, float a) {
      return a * (1.0f - a);
    }
  },

  /**
   * Гиперболический тангенс: выход в [-1, 1], центрирован вокруг нуля
   * (часто сходится быстрее SIGMOID на скрытых слоях).
   */
  TANH {
    @Override
    public float apply(float x) {
      return (float) Math.tanh(x);
    }

    @Override
    public float derivative(float z, float a) {
      return 1.0f - a * a;
    }
  },

  RELU {
    @Override
    public float apply(float x) {
      return Math.max(x, 0.0f);
    }

    @Override
    public float derivative(float z, float a) {
      return z > 0.0f ? 1.0f : 0.0f;
    }
  },

  /**
   * Leaky ReLU (alpha = 0.01): не даёт нейронам «умирать» при отрицательных входах.
   */
  LEAKY_RELU {
    private static final float ALPHA = 0.01f;

    @Override
    public float apply(float x) {
      return x > 0.0f ? x : ALPHA * x;
    }

    @Override
    public float derivative(float z, float a) {
      return z > 0.0f ? 1.0f : ALPHA;
    }
  },

  /**
   * Exponential Linear Unit: гладкая альтернатива ReLU, ускоряет обучение глубоких MLP.
   */
  ELU {
    @Override
    public float apply(float x) {
      return x > 0.0f ? x : (float) (Math.exp(x) - 1.0);
    }

    @Override
    public float derivative(float z, float a) {
      return z > 0.0f ? 1.0f : a + 1.0f;
    }
  },

  /**
   * SiLU / Swish (x * sigmoid(x)): современный стандарт в нейросетевых архитектурах,
   * гладкий и немонотонный.
   */
  SWISH {
    @Override
    public float apply(float x) {
      return x / (1.0f + (float) Math.exp(-x));
    }

    @Override
    public float derivative(float z, float a) {
      float sig = 1.0f / (1.0f + (float) Math.exp(-z));
      return sig + z * sig * (1.0f - sig);
    }
  },

  /**
   * Scaled ELU: самонормализующаяся активация (отлично работает с инициализатором LeCunNormal).
   */
  SELU {
    private static final float ALPHA = 1.6732632f;
    private static final float SCALE = 1.0507010f;

    @Override
    public float apply(float x) {
      return SCALE * (x > 0.0f ? x : ALPHA * ((float) Math.exp(x) - 1.0f));
    }

    @Override
    public float derivative(float z, float a) {
      return z > 0.0f ? SCALE : a + SCALE * ALPHA;
    }
  },

  /**
   * GELU (x * Φ(x), где Φ — функция распределения стандартного нормального закона):
   * гладкая немонотонная активация, стандарт для трансформеров (BERT, GPT).
   *
   * <p>Считается точная форма через erfc, а не tanh-приближение.</p>
   */
  GELU {
    private static final double INV_SQRT_2 = 0.7071067811865476;
    private static final float INV_SQRT_2PI = 0.3989423f;

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public float apply(float x) {
      return x * normalCdf(x);
    }

    // d/dz (z * Φ(z)) = Φ(z) + z * φ(z), φ — плотность стандартного нормального закона
    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public float derivative(float z, float a) {
      return normalCdf(z) + z * INV_SQRT_2PI * (float) Math.exp(-0.5f * z * z);
    }

    /**
     * Φ(x) = erfc(-x / sqrt(2)) / 2. В Java нет erf, поэтому erfc считается приближением
     * Чебышёва из Numerical Recipes (относительная погрешность меньше 1.2e-7).
     * Хвост считается напрямую, без вычитания из 1, чтобы не терять точность при x < 0.
     */
    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    private static float normalCdf(float x) {
      double y = Math.abs(x) * INV_SQRT_2;
      double t = 1.0 / (1.0 + 0.5 * y);
      double poly = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418
        + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587
        + t * (-0.82215223 + t * 0.17087277))))))));
      double tail = 0.5 * t * Math.exp(-y * y + poly);
      return (float) (x < 0.0f ? tail : 1.0 - tail);
    }
  },

  /**
   * Softmax по строке: выходы положительны и в сумме дают 1 — распределение
   * вероятностей по классам для выходного слоя классификатора.
   *
   * <p>Считается сразу по всей строке, поэтому поэлементные {@link #apply(float)}
   * и {@link #derivative(float, float)} не поддерживаются.</p>
   */
  SOFTMAX {
    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public float apply(float x) {
      throw new UnsupportedOperationException("SOFTMAX is computed per row, use forward(z, a)");
    }

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public float derivative(float z, float a) {
      throw new UnsupportedOperationException("SOFTMAX is computed per row, use backward(z, a, dA, dZ)");
    }

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public void forward(FMatrixRMaj z, FMatrixRMaj a) {
      float[] zData = z.data;
      float[] aData = a.data;
      int cols = z.numCols;

      for (int row = 0; row < z.numRows; row++) {
        int offset = row * cols;

        // вычитаем максимум строки, чтобы exp не переполнялся
        float max = Float.NEGATIVE_INFINITY;
        for (int col = 0; col < cols; col++) {
          max = Math.max(max, zData[offset + col]);
        }

        float sum = 0.0f;
        for (int col = 0; col < cols; col++) {
          float e = (float) Math.exp(zData[offset + col] - max);
          aData[offset + col] = e;
          sum += e;
        }

        for (int col = 0; col < cols; col++) {
          aData[offset + col] /= sum;
        }
      }
    }

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public void backward(FMatrixRMaj z, FMatrixRMaj a, FMatrixRMaj dA, FMatrixRMaj dZ) {
      float[] aData = a.data;
      float[] dAData = dA.data;
      float[] dZData = dZ.data;
      int cols = z.numCols;

      // Умножение на якобиан softmax: dZ[i] = a[i] * (dA[i] - sum_j dA[j] * a[j])
      for (int row = 0; row < z.numRows; row++) {
        int offset = row * cols;

        float dot = 0.0f;
        for (int col = 0; col < cols; col++) {
          dot += dAData[offset + col] * aData[offset + col];
        }

        for (int col = 0; col < cols; col++) {
          dZData[offset + col] = aData[offset + col] * (dAData[offset + col] - dot);
        }
      }
    }
  };

  public abstract float apply(float x);

  /**
   * @param z значение до активации (линейная сумма)
   * @param a значение после активации (apply(z))
   */
  public abstract float derivative(float z, float a);

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public void forward(FMatrixRMaj z, FMatrixRMaj a) {
    float[] zData = z.data;
    float[] aData = a.data;
    // после reshape массив data может быть длиннее самой матрицы
    int length = z.getNumElements();
    for (int i = 0; i < length; i++) {
      aData[i] = apply(zData[i]);
    }
  }

  // Обратный проход: умножаем пришедший градиент dA на производную и пишем в dZ
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public void backward(FMatrixRMaj z, FMatrixRMaj a, FMatrixRMaj dA, FMatrixRMaj dZ) {
    float[] zData = z.data;
    float[] aData = a.data;
    float[] dAData = dA.data;
    float[] dZData = dZ.data;
    // после reshape массив data может быть длиннее самой матрицы
    int length = z.getNumElements();
    for (int i = 0; i < length; i++) {
      dZData[i] = dAData[i] * derivative(zData[i], aData[i]);
    }
  }
}
