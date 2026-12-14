package dicves.jnnl.training;

import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.Optimizer;
import dicves.jnnl.utility.WithSupport;

import java.util.Objects;

// created by github.com/dicves-recode
// 2026 1 дек.

/**
 * Настройки обучения. Собирается через {@link #create()}.
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
public final class TrainingConfig {
  private final int epochs;
  private final int batchSize;
  private final boolean shuffle;
  private final int tbpttSteps;
  private final Loss loss;
  private final Optimizer optimizer;
  private final float gradientClipNorm;
  private final boolean gradientClipDebug;

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private TrainingConfig(Builder builder) {
    if (!(builder.gradientClipNorm >= 0f) || Float.isInfinite(builder.gradientClipNorm)) {
      throw new IllegalArgumentException("gradientClipNorm must be finite and >= 0, got " + builder.gradientClipNorm);
    }
    if (builder.epochs <= 0) {
      throw new IllegalArgumentException("epochs must be > 0, got " + builder.epochs);
    }
    if (builder.batchSize <= 0) {
      throw new IllegalArgumentException("batchSize must be > 0, got " + builder.batchSize);
    }
    if (builder.tbpttSteps < 0) {
      throw new IllegalArgumentException("tbpttSteps must be >= 0, got " + builder.tbpttSteps);
    }

    this.epochs = builder.epochs;
    this.batchSize = builder.batchSize;
    this.shuffle = builder.shuffle;
    this.tbpttSteps = builder.tbpttSteps;
    this.loss = Objects.requireNonNull(builder.loss, "loss");
    this.optimizer = Objects.requireNonNull(builder.optimizer, "optimizer");
    this.gradientClipNorm = builder.gradientClipNorm;
    this.gradientClipDebug = builder.gradientClipDebug;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int epochs() {
    return epochs;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int batchSize() {
    return batchSize;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public boolean shuffle() {
    return shuffle;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int tbpttSteps() {
    return tbpttSteps;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public Loss loss() {
    return loss;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public Optimizer optimizer() {
    return optimizer;
  }

  /**
   * Максимальная общая L2-норма градиента; 0 — обрезка выключена.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public float gradientClipNorm() {
    return gradientClipNorm;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public boolean gradientClipDebug() {
    return gradientClipDebug;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static Builder create() {
    return new Builder();
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static class Builder {
    private int epochs;
    private int batchSize;
    private boolean shuffle = true;
    private int tbpttSteps;
    private Loss loss;
    private Optimizer optimizer;
    private float gradientClipNorm;
    private boolean gradientClipDebug;

    public Builder epochs(int epochs) {
      this.epochs = epochs;
      return this;
    }

    public Builder batchSize(int batchSize) {
      this.batchSize = batchSize;
      return this;
    }

    /**
     * Перемешивать ли данные перед каждой эпохой. По умолчанию {@code true}.
     */
    public Builder shuffle(boolean shuffle) {
      this.shuffle = shuffle;
      return this;
    }

    /**
     * Длина куска truncated BPTT. 0 (по умолчанию) — выключен: каждая последовательность
     * идёт в батч целиком и начинается с нулевого состояния. Больше 0 —
     * последовательности режутся на куски такой длины, градиент не выходит
     * за пределы куска, а состояние рекуррентных слоёв переходит в следующий.
     */
    public Builder tbpttSteps(int tbpttSteps) {
      this.tbpttSteps = tbpttSteps;
      return this;
    }

    public Builder loss(Loss loss) {
      this.loss = loss;
      return this;
    }

    public Builder optimizer(Optimizer optimizer) {
      this.optimizer = optimizer;
      return this;
    }

    /**
     * Включает обрезку градиента по общей L2-норме: если норма градиентов всех
     * параметров сети больше {@code maxNorm}, они умножаются на {@code maxNorm / norm}
     * перед шагом оптимизатора. 0 (по умолчанию) — обрезка выключена.
     */
    public Builder gradientClipNorm(float maxNorm) {
      this.gradientClipNorm = maxNorm;
      return this;
    }

    /**
     * Писать ли в консоль каждую обрезку градиента: эпоху, батч, норму до обрезки
     * и множитель. По умолчанию {@code false}. Без {@link #gradientClipNorm(float)}
     * ни на что не влияет.
     */
    public Builder gradientClipDebug(boolean debug) {
      this.gradientClipDebug = debug;
      return this;
    }

    /**
     * @throws IllegalArgumentException если epochs или batchSize не больше 0, tbpttSteps меньше 0
     *                                  либо gradientClipNorm меньше 0 или не конечен
     * @throws NullPointerException     если не заданы loss или optimizer
     */
    public TrainingConfig build() {
      return new TrainingConfig(this);
    }
  }
}
