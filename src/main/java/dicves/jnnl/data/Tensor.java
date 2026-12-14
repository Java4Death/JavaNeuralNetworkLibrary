package dicves.jnnl.data;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

import java.util.Arrays;
import java.util.Objects;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

// created by github.com/dicves-recode
// 2026 29 нояб.
public class Tensor {
  private final Schema schema;
  private float[] data;
  private int samples;

  // steps per sample, 0 until the first sample is finished
  private int stepCount;
  // steps of the current (unfinished) sample
  private int pendingSteps;

  private final float[] staging;
  private final boolean[] staged;
  private int stagedCount;

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private Tensor(Schema schema) {
    this.schema = schema;
    this.data = new float[schema.elementCount()];
    this.staging = new float[schema.elementCount()];
    this.staged = new boolean[schema.elementCount()];
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private Tensor(Schema schema, float[] data, int samples, int stepCount) {
    this.schema = schema;
    this.data = data;
    this.samples = samples;
    this.stepCount = stepCount;
    this.staging = new float[schema.elementCount()];
    this.staged = new boolean[schema.elementCount()];
  }

  public static Tensor withSchema(Schema schema) {
    return new Tensor(schema);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public static Tensor fromMatrix(Schema schema, FMatrixRMaj matrix) {
    int elementCount = schema.elementCount();
    if (matrix.numCols == 0 || matrix.numCols % elementCount != 0) {
      throw new IllegalArgumentException(
        "Matrix shape [" + matrix.numRows + ", " + matrix.numCols + "] does not match schema with "
          + elementCount + " elements"
      );
    }
    float[] data = Arrays.copyOf(matrix.data, matrix.numRows * matrix.numCols);
    return new Tensor(schema, data, matrix.numRows, matrix.numCols / elementCount);
  }

  /**
   * Собирает тензор из матрицы, в которой шаги семпла идут подряд: подходит и
   * [samples × stepCount * elementCount], и [samples * stepCount × elementCount].
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public static Tensor fromMatrix(Schema schema, FMatrixRMaj matrix, int stepCount) {
    int length = matrix.numRows * matrix.numCols;
    int sampleSize = stepCount * schema.elementCount();
    if (sampleSize <= 0 || length % sampleSize != 0) {
      throw new IllegalArgumentException(
        "Matrix shape [" + matrix.numRows + ", " + matrix.numCols + "] does not match "
          + stepCount + " steps of " + schema.elementCount() + " elements"
      );
    }
    return new Tensor(schema, Arrays.copyOf(matrix.data, length), length / sampleSize, stepCount);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public float get(int sampleIndex, int stepIndex, int elementIndex) {
    Objects.checkIndex(sampleIndex, samples);
    Objects.checkIndex(stepIndex, stepCount);
    Objects.checkIndex(elementIndex, schema.elementCount());
    // [sample1: [step1: el1, el2, ...][step2: el1, el2, ...]][sample2: [step1: el1, el2, ...] ...]
    return data[(sampleIndex * stepCount + stepIndex) * schema.elementCount() + elementIndex];
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public float get(int sampleIndex, int stepIndex, String elementName) {
    return get(sampleIndex, stepIndex, schema.indexOf(elementName));
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public float get(int sampleIndex, int elementIndex) {
    return get(sampleIndex, 0, elementIndex);
  }

  public float get(int sampleIndex, String elementName) {
    return get(sampleIndex, schema.indexOf(elementName));
  }

  public float get(int elementIndex) {
    return get(0, elementIndex);
  }

  public float get(String elementName) {
    return get(0, schema.indexOf(elementName));
  }

  /**
   * Добавляет семпл из одного шага. Для последовательностей используйте
   * {@link #addStep(float[])} и {@link #finishSample()}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public Tensor addSample(float[] sample) {
    if (pendingSteps > 0) {
      throw new IllegalStateException(
        "Current sample already has " + pendingSteps + " steps, call finishSample() first");
    }
    if (stepCount > 1) {
      throw new IllegalStateException("Expected " + stepCount + " steps per sample, got 1");
    }

    addStep(sample);
    return closeSample();
  }

  /**
   * Добавляет шаг последовательности в текущий семпл. Семпл завершается вызовом
   * {@link #finishSample()}; у всех семплов должно быть одинаковое число шагов.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public Tensor addStep(float[] step) {
    if (step.length != schema.elementCount()) {
      throw new IllegalArgumentException(
        "Expected " + schema.elementCount() + " elements, got " + step.length);
    }

    writeStep(step);
    return this;
  }

  public Tensor put(int elementIndex, float value) {
    if (elementIndex < 0 || elementIndex >= schema.elementCount()) {
      throw new IndexOutOfBoundsException(
        "Element index " + elementIndex + " out of range [0, " + schema.elementCount() + ")");
    }
    if (!staged[elementIndex]) {
      stagedCount++;
    }
    staging[elementIndex] = value;
    staged[elementIndex] = true;
    return this;
  }

  public Tensor put(String elementName, float value) {
    int idx = schema.indexOf(elementName);
    if (idx < 0) {
      throw new IllegalArgumentException("Unknown element: " + elementName);
    }
    return put(idx, value);
  }

  /**
   * Завершает шаг последовательности, собранный через {@code put}, и добавляет его
   * в текущий семпл.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public Tensor finishStep() {
    if (stagedCount != schema.elementCount()) {
      String missing = IntStream.range(0, staged.length)
        .filter(i -> !staged[i])
        .mapToObj(schema::nameOf)
        .collect(Collectors.joining(", "));
      throw new IllegalStateException("Step is incomplete, missing: " + missing);
    }

    writeStep(staging);

    Arrays.fill(staged, false);
    stagedCount = 0;
    return this;
  }

  /**
   * Завершает текущий семпл. Значения, собранные через {@code put}, становятся его
   * последним шагом, поэтому семпл из одного шага не требует {@link #finishStep()}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public Tensor finishSample() {
    if (stagedCount > 0 || pendingSteps == 0) {
      finishStep();
    }
    return closeSample();
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private void writeStep(float[] step) {
    if (stepCount > 0 && pendingSteps >= stepCount) {
      throw new IllegalStateException(
        "Sample is full: " + stepCount + " steps max");
    }

    // [sample1: step1, step2][sample2: step1, ...]
    //                                         ^
    // finished samples + pending steps offsets to next free space
    int offset = (samples * stepCount + pendingSteps) * schema.elementCount();
    if (offset + step.length > data.length) {
      data = Arrays.copyOf(data, Math.max(data.length * 2, offset + step.length));
    }

    System.arraycopy(step, 0, data, offset, step.length);
    pendingSteps++;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private Tensor closeSample() {
    if (stepCount > 0 && pendingSteps != stepCount) {
      throw new IllegalStateException(
        "Expected " + stepCount + " steps per sample, got " + pendingSteps);
    }

    stepCount = pendingSteps;
    pendingSteps = 0;
    samples++;
    return this;
  }

  public Schema schema() {
    return schema;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int sampleCount() {
    return samples;
  }

  /**
   * Число шагов последовательности в каждом семпле (0, пока нет ни одного семпла).
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int stepCount() {
    return stepCount;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public float[] dataClone() {
    return Arrays.copyOf(data, samples * stepCount * schema.elementCount());
  }

  /**
   * Матрица [samples × stepCount * elementCount]: шаги семпла идут в строке подряд.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public FMatrixRMaj toMatrix() {
    FMatrixRMaj matrix = new FMatrixRMaj(samples, Math.max(stepCount, 1) * schema.elementCount());
    System.arraycopy(data, 0, matrix.data, 0, samples * stepCount * schema.elementCount());
    return matrix;
  }
}
