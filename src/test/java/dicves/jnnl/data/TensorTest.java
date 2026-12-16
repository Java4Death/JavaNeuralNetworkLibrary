package dicves.jnnl.data;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.XavierNormal;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
class TensorTest {
  private static final Schema SCHEMA = Schema.of("a", "b");

  @Test
  void samplesGrowWithoutLimit() {
    Tensor tensor = Tensor.withSchema(SCHEMA);
    for (int i = 0; i < 100; i++) {
      tensor.addSample(new float[]{i, -i});
    }

    assertEquals(100, tensor.sampleCount());
    assertEquals(1, tensor.stepCount());
    assertEquals(99f, tensor.get(99, "a"));
    assertEquals(-99f, tensor.get(99, "b"));
    assertEquals(200, tensor.dataClone().length);
  }

  @Test
  void stepsFormSequenceInsideSample() {
    Tensor tensor = Tensor.withSchema(SCHEMA)
      .addStep(new float[]{1f, 2f})
      .addStep(new float[]{3f, 4f})
      .finishSample()
      .put("a", 5f).put("b", 6f).finishStep()
      .put("a", 7f).put("b", 8f)
      .finishSample();

    assertEquals(2, tensor.sampleCount());
    assertEquals(2, tensor.stepCount());
    assertEquals(4f, tensor.get(0, 1, "b"));
    assertEquals(5f, tensor.get(1, 0, "a"));
    assertEquals(8f, tensor.get(1, 1, 1));

    FMatrixRMaj matrix = tensor.toMatrix();
    assertEquals(2, matrix.numRows);
    assertEquals(4, matrix.numCols);
    assertArrayEquals(new float[]{1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f}, matrix.data);

    Tensor restored = Tensor.fromMatrix(SCHEMA, matrix);
    assertEquals(2, restored.stepCount());
    assertEquals(7f, restored.get(1, 1, "a"));
  }

  @Test
  void rejectsSamplesWithDifferentStepCount() {
    Tensor tensor = Tensor.withSchema(SCHEMA)
      .addStep(new float[]{1f, 2f})
      .addStep(new float[]{3f, 4f})
      .finishSample();

    tensor.addStep(new float[]{5f, 6f});
    assertThrows(IllegalStateException.class, tensor::finishSample);

    tensor.addStep(new float[]{7f, 8f});
    assertThrows(IllegalStateException.class, () -> tensor.addStep(new float[]{9f, 10f}));
    assertThrows(IllegalStateException.class, () -> tensor.addSample(new float[]{9f, 10f}));

    tensor.finishSample();
    assertEquals(2, tensor.sampleCount());
  }

  @Test
  void rejectsIncompleteStep() {
    Tensor tensor = Tensor.withSchema(SCHEMA).put("a", 1f);

    assertThrows(IllegalStateException.class, tensor::finishStep);
    assertThrows(IllegalStateException.class, tensor::finishSample);
    assertThrows(IllegalStateException.class, () -> Tensor.withSchema(SCHEMA).finishSample());
  }

  @Test
  void predictAcceptsAnySampleCount() {
    NN nn = NN.create().seed(42)
      .inputSchema(SCHEMA)
      .outputSchema(Schema.of("result"))
      .layer(new LayerConfig(4, Activation.TANH))
      .layer(new LayerConfig(1, Activation.LINEAR))
      .weightInitializer(new XavierNormal())
      .build();

    float[][] inputs = {{0.1f, 0.2f}, {0.3f, -0.4f}, {-0.5f, 0.6f}};

    Tensor batch = Tensor.withSchema(SCHEMA);
    for (float[] input : inputs) batch.addSample(input);
    Tensor batchOut = nn.predict(batch);
    assertEquals(3, batchOut.sampleCount());

    // меньший батч после большего не должен захватывать старые значения буферов
    for (int i = 0; i < inputs.length; i++) {
      Tensor single = nn.predict(Tensor.withSchema(SCHEMA).addSample(inputs[i]));
      assertEquals(1, single.sampleCount());
      assertEquals(batchOut.get(i, 0), single.get(0), 1e-6f);
    }

    // без рекуррентных слоёв шаги последовательности считаются независимо
    Tensor sequence = Tensor.withSchema(SCHEMA)
      .addStep(inputs[0])
      .addStep(inputs[1])
      .finishSample();
    Tensor sequenceOut = nn.predict(sequence);
    assertEquals(1, sequenceOut.sampleCount());
    assertEquals(2, sequenceOut.stepCount());
    assertEquals(batchOut.get(0, 0), sequenceOut.get(0, 0, 0), 1e-6f);
    assertEquals(batchOut.get(1, 0), sequenceOut.get(0, 1, 0), 1e-6f);
  }
}
