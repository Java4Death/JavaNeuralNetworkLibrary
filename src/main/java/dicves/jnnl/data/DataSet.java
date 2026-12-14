package dicves.jnnl.data;

import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;

// created by github.com/dicves-recode
// 2026 1 дек.
public class DataSet {
  private final Schema inputSchema;
  private final Schema outputSchema;
  // Каждый элемент — одна последовательность: шаги подряд, [steps * elementCount]
  private final List<float[]> inputs = new ArrayList<>();
  private final List<float[]> targets = new ArrayList<>();

  private int minSteps = Integer.MAX_VALUE;
  private int maxSteps;

  public DataSet(Schema inputSchema, Schema outputSchema) {
    this.inputSchema = inputSchema;
    this.outputSchema = outputSchema;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public DataSet add(float[] input, float[] target) {
    if (input.length != inputSchema.elementCount() || target.length != outputSchema.elementCount()) {
      throw new IllegalArgumentException("Sample dimensions do not match schemas");
    }
    inputs.add(input.clone());
    targets.add(target.clone());
    trackSteps(1);
    return this;
  }

  /**
   * Добавляет последовательность: {@code inputs[step]} — вход шага,
   * {@code targets[step]} — правильный ответ на этом шаге.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public DataSet addSequence(float[][] inputs, float[][] targets) {
    if (inputs.length == 0 || inputs.length != targets.length) {
      throw new IllegalArgumentException(
        "Sequence must have the same non-zero number of input and target steps, got "
          + inputs.length + " and " + targets.length);
    }

    this.inputs.add(flatten(inputs, inputSchema.elementCount()));
    this.targets.add(flatten(targets, outputSchema.elementCount()));
    trackSteps(inputs.length);
    return this;
  }

  /**
   * Добавляет последовательность, уже разложенную в плоский массив:
   * шаги идут подряд, по {@code inputSchema.elementCount()} (или
   * {@code outputSchema.elementCount()}) значений на шаг.
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public DataSet addFlatSequence(float[] input, float[] target, int steps) {
    if (steps <= 0) {
      throw new IllegalArgumentException("Sequence must have at least one step, got " + steps);
    }

    long expectedInput = (long) steps * inputSchema.elementCount();
    long expectedTarget = (long) steps * outputSchema.elementCount();
    if (input.length != expectedInput || target.length != expectedTarget) {
      throw new IllegalArgumentException(
        "Flat sequence dimensions do not match schemas: expected "
          + expectedInput + " input and " + expectedTarget + " target values, got "
          + input.length + " and " + target.length);
    }

    inputs.add(input.clone());
    targets.add(target.clone());
    trackSteps(steps);
    return this;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private static float[] flatten(float[][] steps, int elementCount) {
    float[] flat = new float[steps.length * elementCount];
    for (int step = 0; step < steps.length; step++) {
      if (steps[step].length != elementCount) {
        throw new IllegalArgumentException(
          "Step " + step + ": expected " + elementCount + " elements, got " + steps[step].length);
      }
      System.arraycopy(steps[step], 0, flat, step * elementCount, elementCount);
    }
    return flat;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private void trackSteps(int steps) {
    minSteps = Math.min(minSteps, steps);
    maxSteps = Math.max(maxSteps, steps);
  }

  public int size() {
    return inputs.size();
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public Schema inputSchema() {
    return inputSchema;
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public Schema outputSchema() {
    return outputSchema;
  }

  /**
   * Число шагов в последовательности.
   *
   * @throws IndexOutOfBoundsException если индекс вне диапазона
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public int sequenceSteps(int sequenceIndex) {
    Objects.checkIndex(sequenceIndex, inputs.size());
    int elementCount = inputSchema.elementCount();
    if (elementCount == 0) {
      throw new IllegalStateException("Input schema has no elements");
    }
    return inputs.get(sequenceIndex).length / elementCount;
  }

  /**
   * Вход последовательности в том же виде, в котором он хранится внутри:
   * шаги идут подряд, по {@code inputSchema.elementCount()} значений на шаг.
   * Возвращается копия.
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public float[] inputSequence(int sequenceIndex) {
    Objects.checkIndex(sequenceIndex, inputs.size());
    return inputs.get(sequenceIndex).clone();
  }

  /**
   * Правильные ответы последовательности в том же виде, в котором они хранятся
   * внутри: шаги идут подряд, по {@code outputSchema.elementCount()} значений на шаг.
   * Возвращается копия.
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public float[] targetSequence(int sequenceIndex) {
    Objects.checkIndex(sequenceIndex, targets.size());
    return targets.get(sequenceIndex).clone();
  }

  /**
   * Добавляет все последовательности другого датасета в конец этого.
   *
   * @throws IllegalArgumentException если схемы датасетов не совпадают
   */
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public DataSet addAll(DataSet other) {
    if (other == null) {
      throw new IllegalArgumentException("Other data set is null");
    }
    if (!inputSchema.equals(other.inputSchema) || !outputSchema.equals(other.outputSchema)) {
      throw new IllegalArgumentException(
        "Data set schemas do not match: this " + inputSchema + " -> " + outputSchema
          + ", other " + other.inputSchema + " -> " + other.outputSchema);
    }

    for (int i = 0; i < other.inputs.size(); i++) {
      inputs.add(other.inputs.get(i).clone());
      targets.add(other.targets.get(i).clone());
    }
    if (!other.inputs.isEmpty()) {
      minSteps = Math.min(minSteps, other.minSteps);
      maxSteps = Math.max(maxSteps, other.maxSteps);
    }
    return this;
  }

  /**
   * Число шагов каждой последовательности в одном батче.
   *
   * @param tbpttSteps длина куска truncated BPTT; 0 — последовательности идут в батч целиком
   * @throws IllegalArgumentException если последовательность короче куска или, при
   *                                  {@code tbpttSteps == 0}, последовательности разной длины
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public int batchSteps(int tbpttSteps) {
    if (inputs.isEmpty()) return Math.max(tbpttSteps, 1);

    if (tbpttSteps > 0) {
      if (minSteps < tbpttSteps) {
        throw new IllegalArgumentException(
          "Sequence of " + minSteps + " steps is shorter than tbpttSteps (" + tbpttSteps + ")");
      }
      return tbpttSteps;
    }

    if (minSteps != maxSteps) {
      throw new IllegalArgumentException(
        "Sequences have different lengths (" + minSteps + ".." + maxSteps + "), set tbpttSteps to train on them");
    }
    return maxSteps;
  }

  /**
   * Нарезает датасет на батчи фиксированного размера. Строка батча — это поток:
   * он идёт по своей последовательности кусками по {@link #batchSteps(int)} шагов,
   * а когда она заканчивается, берёт следующую и помечается в {@link Batch#resets()}.
   * Неполный хвост последовательности и неполные батчи отбрасываются.
   *
   * @param shuffle перемешивает порядок последовательностей, но не шагов внутри них
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public List<Batch> createBatches(int batchSize, int tbpttSteps, boolean shuffle, Random random) {
    int total = inputs.size();
    if (batchSize > total) {
      throw new IllegalArgumentException("batchSize (" + batchSize + ") > dataset size (" + total + ")");
    }

    int steps = batchSteps(tbpttSteps);
    int inputWidth = steps * inputSchema.elementCount();
    int targetWidth = steps * outputSchema.elementCount();

    List<Integer> indices = new ArrayList<>(total);
    for (int i = 0; i < total; i++) indices.add(i);
    if (shuffle) Collections.shuffle(indices, random);

    // Текущая последовательность каждой строки и число уже отданных кусков
    int[] sequence = new int[batchSize];
    int[] chunk = new int[batchSize];
    int next = 0;

    List<Batch> batches = new ArrayList<>();

    for (boolean first = true; ; first = false) {
      boolean[] resets = new boolean[batchSize];

      for (int row = 0; row < batchSize; row++) {
        boolean finished = first || (chunk[row] + 1) * inputWidth > inputs.get(sequence[row]).length;
        if (!finished) continue;

        // берём полные батчи под наш fixed-size буфер!
        if (next == total) return batches;

        sequence[row] = indices.get(next++);
        chunk[row] = 0;
        resets[row] = true;
      }

      FMatrixRMaj xBatch = new FMatrixRMaj(batchSize * steps, inputSchema.elementCount());
      FMatrixRMaj yBatch = new FMatrixRMaj(batchSize * steps, outputSchema.elementCount());

      for (int row = 0; row < batchSize; row++) {
        int idx = sequence[row];
        System.arraycopy(inputs.get(idx), chunk[row] * inputWidth, xBatch.data, row * inputWidth, inputWidth);
        System.arraycopy(targets.get(idx), chunk[row] * targetWidth, yBatch.data, row * targetWidth, targetWidth);
        chunk[row]++;
      }
      batches.add(new Batch(xBatch, yBatch, resets));
    }
  }

  /**
   * @param x      [batchSize * steps × inputs], шаги одной строки батча идут подряд
   * @param y      [batchSize * steps × outputs]
   * @param resets строки батча, в которых началась новая последовательность
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public record Batch(FMatrixRMaj x, FMatrixRMaj y, boolean[] resets) {}
}
