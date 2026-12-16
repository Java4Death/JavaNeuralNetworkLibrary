package dicves.jnnl;

import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.impl.SGD;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.utility.WithSupport;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class NNTest {
  private static final Schema IN = Schema.of("a", "b");
  private static final Schema OUT = Schema.of("result");

  @Test
  void buildsValidNetwork() {
    NN nn = valid().build();

    assertEquals(2, nn.layers().length);
  }

  @Test
  void rejectsMissingOrEmptySchemas() {
    assertBuildFails("inputSchema is not set", valid().inputSchema(null));
    assertBuildFails("outputSchema is not set", valid().outputSchema(null));
    assertBuildFails("inputSchema has no elements", valid().inputSchema(Schema.of()));
    assertBuildFails("outputSchema has no elements", valid().outputSchema(Schema.of()));
  }

  @Test
  void rejectsNetworkWithoutLayers() {
    assertBuildFails("at least one layer", NN.create().inputSchema(IN).outputSchema(OUT));
  }

  @Test
  void rejectsInvalidLayers() {
    assertBuildFails("Layer 0 is null", withLayers((LayerConfig) null));
    assertBuildFails("Layer 0 has no type", withLayers(new LayerConfig(null, 1, Activation.LINEAR)));
    assertBuildFails("Layer 0 must have hiddenDim > 0",
      withLayers(LayerConfig.dense(0, Activation.TANH), LayerConfig.dense(1, Activation.LINEAR)));
    assertBuildFails("Dense layer 1 has no activation",
      withLayers(LayerConfig.gru(4), LayerConfig.dense(1, null)));
  }

  @Test
  void rejectsLastLayerNotMatchingOutputSchema() {
    assertBuildFails("Last layer has 3 neurons, but outputSchema has 1 elements",
      withLayers(LayerConfig.dense(4, Activation.TANH), LayerConfig.dense(3, Activation.LINEAR)));
  }

  @Test
  void trainRejectsDataSetWithOtherSchemas() {
    NN nn = valid().build();
    TrainingConfig config = TrainingConfig.create()
      .epochs(1)
      .batchSize(1)
      .loss(Loss.MSE)
      .optimizer(new SGD(0.1f))
      .build();

    assertTrainFails(nn, config, new DataSet(Schema.of("a", "b", "c"), OUT));
    assertTrainFails(nn, config, new DataSet(IN, Schema.of("result", "extra")));
    // размеры совпадают, но это другие элементы
    assertTrainFails(nn, config, new DataSet(Schema.of("b", "a"), OUT));

    assertNotNull(nn.train(new DataSet(Schema.of("a", "b"), Schema.of("result")), config));
  }

  private static void assertTrainFails(NN nn, TrainingConfig config, DataSet dataSet) {
    IllegalArgumentException error = assertThrows(IllegalArgumentException.class, () -> nn.train(dataSet, config));
    assertTrue(error.getMessage().contains("Data set schemas do not match the network"),
      "unexpected message: " + error.getMessage());
  }

  private static NN.Builder valid() {
    return withLayers(LayerConfig.dense(4, Activation.TANH), LayerConfig.dense(1, Activation.LINEAR));
  }

  private static NN.Builder withLayers(LayerConfig... layers) {
    NN.Builder builder = NN.create().inputSchema(IN).outputSchema(OUT);
    for (LayerConfig layer : layers) builder.layer(layer);
    return builder;
  }

  private static void assertBuildFails(String expectedMessagePart, NN.Builder builder) {
    IllegalStateException error = assertThrows(IllegalStateException.class, builder::build);
    assertTrue(error.getMessage().contains(expectedMessagePart), "unexpected message: " + error.getMessage());
  }
}
