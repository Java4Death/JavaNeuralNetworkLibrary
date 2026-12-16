package dicves.jnnl.optimizer.impl;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.layer.impl.Dense;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.XavierNormal;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AdamTest {

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void firstStepMatchesBiasCorrectedAdam() {
    // Dense(2 in, 2 out, LINEAR): w = 2x2, b = 1x2
    Dense layer = new Dense(2, 2, Activation.LINEAR);
    FMatrixRMaj[] params = layer.parameters();
    FMatrixRMaj[] grads = layer.gradients();

    float[] paramBefore = params[0].data.clone();
    float[] grad = {0.5f, -2.0f, 0.0f, 1.5f};
    grads[0].data = grad.clone();

    float lr = 0.01f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    Adam adam = new Adam(lr, beta1, beta2, eps);
    adam.init(new Layer[]{layer});
    adam.step(new Layer[]{layer});

    // На первом шаге m_hat = g, v_hat = g^2, поэтому шаг ~= lr * sign(g).
    float[] actual = params[0].data;
    for (int i = 0; i < grad.length; i++) {
      float expected = paramBefore[i] - lr * grad[i] / (Math.abs(grad[i]) + eps);
      assertEquals(expected, actual[i], 1e-6f, "param[" + i + "]");
    }
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void convergesOnXor() {
    Schema inputSchema = Schema.of("a", "b");
    Schema outputSchema = Schema.of("result");

    NN nn = NN.create().seed(42)
      .inputSchema(inputSchema)
      .outputSchema(outputSchema)
      .layer(new LayerConfig(4, Activation.SWISH))
      .layer(new LayerConfig(1, Activation.LINEAR))
      .weightInitializer(new XavierNormal())
      .build();

    DataSet dataSet = new DataSet(inputSchema, outputSchema)
      .add(new float[]{0f, 0f}, new float[]{0f})
      .add(new float[]{0f, 1f}, new float[]{1f})
      .add(new float[]{1f, 0f}, new float[]{1f})
      .add(new float[]{1f, 1f}, new float[]{0f});

    TrainingConfig config = TrainingConfig.create()
      .epochs(2_000)
      .batchSize(4)
      .loss(Loss.MSE)
      .optimizer(new Adam(0.01f))
      .build();

    TrainingResult result = nn.train(dataSet, config).start();

    assertEquals(2_000, result.epochsCompleted());
    assertTrue(result.finalLoss() < result.startLoss(), "loss did not decrease");
    assertTrue(result.finalLoss() < 0.05f, "Adam did not converge on XOR, loss=" + result.finalLoss());
  }
}
