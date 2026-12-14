package dicves.jnnl.loss;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

// created by github.com/dicves-recode
// 2026 1 дек.
public enum Loss {
  /**
   * Mean Squared Error — стандарт для регрессии, сильно штрафует за большие выбросы.
   */
  MSE {
    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float sum = 0.0f;

      for (int i = 0; i < predData.length; i++) {
        float diff = predData[i] - targData[i];
        sum += diff * diff;
      }
      return sum / predData.length;
    }

    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      float scale = 2.0f / predData.length;

      for (int i = 0; i < predData.length; i++) {
        outData[i] = scale * (predData[i] - targData[i]);
      }
    }
  },

  /**
   * Mean Absolute Error — устойчива к выбросам в данных, постоянный по модулю градиент.
   */
  MAE {
    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float sum = 0.0f;

      for (int i = 0; i < predData.length; i++) {
        sum += Math.abs(predData[i] - targData[i]);
      }
      return sum / predData.length;
    }

    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      float scale = 1.0f / predData.length;

      for (int i = 0; i < predData.length; i++) {
        float diff = predData[i] - targData[i];
        outData[i] = diff > 0.0f ? scale : (diff < 0.0f ? -scale : 0.0f);
      }
    }
  },

  /**
   * Log-Cosh Loss — ведёт себя как MSE при малых ошибках и как MAE при больших,
   * но остаётся везде гладкой (дважды дифференцируемой).
   */
  LOG_COSH {
    private static final float ABS_DIFF_LIMIT = 20;

    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float sum = 0.0f;

      for (int i = 0; i < predData.length; i++) {
        float absDiff = Math.abs(predData[i] - targData[i]);
        // защита от переполнения Math.cosh
        if (absDiff > ABS_DIFF_LIMIT) {
          sum += absDiff - 0.6931472f; // |x| - ln(2)
        } else {
          sum += (float) Math.log(Math.cosh(absDiff));
        }
      }
      return sum / predData.length;
    }

    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      float scale = 1.0f / predData.length;

      for (int i = 0; i < predData.length; i++) {
        outData[i] = scale * (float) Math.tanh(predData[i] - targData[i]);
      }
    }
  },

  /**
   * Huber Loss (delta = 1.0) — золотой стандарт для RL и зашумлённых данных:
   * квадратичный при |diff| <= 1, линейный при |diff| > 1.
   */
  HUBER {
    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float sum = 0.0f;

      for (int i = 0; i < predData.length; i++) {
        float absDiff = Math.abs(predData[i] - targData[i]);
        if (absDiff <= 1.0f) {
          sum += 0.5f * absDiff * absDiff;
        } else {
          sum += absDiff - 0.5f;
        }
      }
      return sum / predData.length;
    }

    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      float scale = 1.0f / predData.length;

      for (int i = 0; i < predData.length; i++) {
        float diff = predData[i] - targData[i];
        float clipped = Math.clamp(diff, -1.0f, 1.0f);
        outData[i] = scale * clipped;
      }
    }
  },

  /**
   * Binary Cross-Entropy — главный стандарт для бинарной классификации (0 / 1)
   * в паре с SIGMOID на выходном слое (идеально для детекта чит / не чит).
   */
  BINARY_CROSS_ENTROPY {
    private static final float EPS = 1e-7f;

    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float sum = 0.0f;

      for (int i = 0; i < predData.length; i++) {
        float p = Math.clamp(predData[i], EPS, 1.0f - EPS);
        float t = targData[i];
        sum -= t * (float) Math.log(p) + (1.0f - t) * (float) Math.log(1.0f - p);
      }
      return sum / predData.length;
    }

    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      float scale = 1.0f / predData.length;

      for (int i = 0; i < predData.length; i++) {
        float p = Math.clamp(predData[i], EPS, 1.0f - EPS);
        float t = targData[i];
        outData[i] = scale * ((p - t) / (p * (1.0f - p)));
      }
    }
  },

  /**
   * Categorical Cross-Entropy — стандарт для выбора одного класса из многих
   * в паре с SOFTMAX на выходном слое. Каждая строка target — one-hot или
   * распределение вероятностей. Усредняется по строкам, а не по элементам,
   * поэтому значение — это средний {@code -ln(p)} правильного класса.
   */
  CATEGORICAL_CROSS_ENTROPY {
    private static final float EPS = 1e-7f;

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public float compute(FMatrixRMaj predicted, FMatrixRMaj target) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      int length = predicted.getNumElements();
      float sum = 0.0f;

      for (int i = 0; i < length; i++) {
        float t = targData[i];
        if (t != 0.0f) {
          sum -= t * (float) Math.log(Math.max(EPS, predData[i]));
        }
      }
      return sum / predicted.numRows;
    }

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    @Override
    public void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut) {
      float[] predData = predicted.data;
      float[] targData = target.data;
      float[] outData = dAOut.data;
      int length = predicted.getNumElements();
      float scale = 1.0f / predicted.numRows;

      for (int i = 0; i < length; i++) {
        outData[i] = -scale * targData[i] / Math.max(EPS, predData[i]);
      }
    }
  };

  public abstract float compute(FMatrixRMaj predicted, FMatrixRMaj target);

  public abstract void gradient(FMatrixRMaj predicted, FMatrixRMaj target, FMatrixRMaj dAOut);
}
