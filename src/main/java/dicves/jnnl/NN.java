package dicves.jnnl;

import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.data.Tensor;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.layer.LayerType;
import dicves.jnnl.layer.impl.Dense;
import dicves.jnnl.layer.impl.GRU;
import dicves.jnnl.layer.impl.LSTM;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.training.TrainingTask;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.WeightInitializer;
import org.ejml.data.FMatrixRMaj;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;

// created by github.com/dicves-recode
// 2026 29 нояб.
public class NN {
  private final Schema inputSchema;
  private final Schema outputSchema;
  private final Layer[] layers;

  private final Random random;

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private NN(
     Schema inputSchema, Schema outputSchema,
     List<LayerConfig> layerConfigs,
     WeightInitializer weightInitializer,
     Long seed
  ) {
    this.inputSchema = inputSchema;
    this.outputSchema = outputSchema;
    this.layers = new Layer[layerConfigs.size()];
    this.random = seed != null ? new Random(seed) : new Random();

    if (weightInitializer != null && seed != null)
      weightInitializer.setSeed(seed);

    int nextLayerInputDim = inputSchema.elementCount();

    for (int i = 0; i < layerConfigs.size(); i++) {
      LayerConfig config = layerConfigs.get(i);

      Layer newLayer = switch (config.type()) {
        case DENSE -> new Dense(nextLayerInputDim, config.hiddenDim(), config.activation());
        case GRU -> new GRU(nextLayerInputDim, config.hiddenDim());
        case LSTM -> new LSTM(nextLayerInputDim, config.hiddenDim());
      };

      if (weightInitializer != null) {
        newLayer.initialize(weightInitializer);
      }

      layers[i] = newLayer;
      nextLayerInputDim = config.hiddenDim();
    }

  }

  public Schema inputSchema() {
    return inputSchema;
  }

  public Schema outputSchema() {
    return outputSchema;
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  public Layer[] layers() {
    return layers;
  }

  /**
   * Возвращает ответ на каждый шаг каждого семпла. Рекуррентные слои продолжают
   * с состояния, оставшегося от предыдущего вызова, пока число семплов не
   * изменится или не будет вызван {@link #resetState()}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public Tensor predict(Tensor input) {
    if (!input.schema().equals(inputSchema))
      throw new IllegalArgumentException("Unexpected Schema");
    if (input.sampleCount() == 0)
      throw new IllegalArgumentException("Tensor has no samples");

    int steps = input.stepCount();

    // [samples × steps * elements] -> [samples * steps × elements], данные те же
    FMatrixRMaj x = input.toMatrix();
    x.reshape(input.sampleCount() * steps, inputSchema.elementCount());

    for (Layer layer : layers) {
      x = layer.predict(x, steps);
    }

    return Tensor.fromMatrix(outputSchema, x, steps);
  }

  /**
   * Сбрасывает состояние рекуррентных слоёв, накопленное в {@link #predict(Tensor)}.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public void resetState() {
    for (Layer layer : layers) {
      layer.resetState();
    }
  }

  /**
   * Создаёт задачу обучения для этой сети. Функция потерь и оптимизатор берутся
   * из {@code config}. Полученную задачу можно запустить синхронно через
   * {@link TrainingTask#start()} или асинхронно через {@link TrainingTask#startAsync()}.
   *
   * @throws IllegalArgumentException если схемы датасета не совпадают со схемами сети
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public TrainingTask train(DataSet dataSet, TrainingConfig config) {
    Objects.requireNonNull(dataSet, "dataSet");
    if (!inputSchema.equals(dataSet.inputSchema()) || !outputSchema.equals(dataSet.outputSchema())) {
      throw new IllegalArgumentException(
        "Data set schemas do not match the network: network " + inputSchema + " -> " + outputSchema
          + ", data set " + dataSet.inputSchema() + " -> " + dataSet.outputSchema());
    }

    return new TrainingTask(dataSet, config, layers, outputSchema.elementCount(), random);
  }

  public int parameterCount() {
    int params = 0;

    for (Layer layer : layers) {
      params += layer.parameterCount();
    }

    return params;
  }

  public static Builder create() {
    return new Builder();
  }

  public static class Builder {
    private Schema inputSchema;
    private Schema outputSchema;
    private final List<LayerConfig> layerConfigs = new ArrayList<>();
    private WeightInitializer weightInitializer;
    private Long seed;

    @WithSupport(model = "Claude Fable Latest", onlyEdited = false)
    public Builder seed(long seed) {
      this.seed = seed;
      return this;
    }

    public Builder inputSchema(Schema inputSchema) {
      this.inputSchema = inputSchema;
      return this;
    }

    public Builder outputSchema(Schema outputSchema) {
      this.outputSchema = outputSchema;
      return this;
    }

    public Builder layer(LayerConfig config) {
      layerConfigs.add(config);
      return this;
    }

    public Builder weightInitializer(WeightInitializer weightInitializer) {
      this.weightInitializer = weightInitializer;
      return this;
    }

    /**
     * @throws IllegalStateException если не задана или пуста входная, или выходная схема,
     *                               нет ни одного слоя, слой описан неверно либо размер
     *                               последнего слоя не совпадает с выходной схемой
     */
    @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
    public NN build() {
      validate();
      return new NN(inputSchema, outputSchema, layerConfigs, weightInitializer, seed);
    }

    @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
    private void validate() {
      if (inputSchema == null) throw new IllegalStateException("inputSchema is not set");
      if (outputSchema == null) throw new IllegalStateException("outputSchema is not set");
      if (inputSchema.elementCount() == 0) throw new IllegalStateException("inputSchema has no elements");
      if (outputSchema.elementCount() == 0) throw new IllegalStateException("outputSchema has no elements");
      if (layerConfigs.isEmpty()) throw new IllegalStateException("Network must have at least one layer");

      for (int i = 0; i < layerConfigs.size(); i++) {
        LayerConfig config = layerConfigs.get(i);

        if (config == null) throw new IllegalStateException("Layer " + i + " is null");
        if (config.type() == null) throw new IllegalStateException("Layer " + i + " has no type");
        if (config.hiddenDim() <= 0) {
          throw new IllegalStateException("Layer " + i + " must have hiddenDim > 0, got " + config.hiddenDim());
        }
        if (config.type() == LayerType.DENSE && config.activation() == null) {
          throw new IllegalStateException("Dense layer " + i + " has no activation");
        }
      }

      int lastDim = layerConfigs.getLast().hiddenDim();
      if (lastDim != outputSchema.elementCount()) {
        throw new IllegalStateException(
          "Last layer has " + lastDim + " neurons, but outputSchema has "
            + outputSchema.elementCount() + " elements");
      }
    }
  }
}
