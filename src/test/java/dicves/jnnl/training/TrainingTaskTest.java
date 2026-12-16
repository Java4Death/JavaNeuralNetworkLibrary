package dicves.jnnl.training;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.impl.SGD;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.XavierNormal;
import org.ejml.data.FMatrixRMaj;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class TrainingTaskTest {
  private static final int EPOCHS = 30;
  private static final Schema INPUT_SCHEMA = Schema.of("a", "b");
  private static final Schema OUTPUT_SCHEMA = Schema.of("result");

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void pauseStopsProgressAndResumeCompletesTraining() throws Exception {
    TrainingTask task = newTask(EPOCHS, 4);

    AtomicInteger epochs = new AtomicInteger();
    AtomicBoolean paused = new AtomicBoolean();
    CountDownLatch pauseLatch = new CountDownLatch(1);
    CountDownLatch finishLatch = new CountDownLatch(1);
    AtomicReference<TrainingResult> result = new AtomicReference<>();

    // pause() вызывается из воркера => после callback следующая эпоха точно упрётся в паузу
    task.onEpoch(epoch -> {
      epochs.incrementAndGet();
      if (epoch.epoch() == 3 && paused.compareAndSet(false, true)) {
        task.pause();
        pauseLatch.countDown();
      }
    });
    task.onFinish(r -> {
      result.set(r);
      finishLatch.countDown();
    });

    task.startAsync();
    assertTrue(pauseLatch.await(5, TimeUnit.SECONDS), "training did not reach pause point");

    int frozen = epochs.get();
    assertFalse(finishLatch.await(150, TimeUnit.MILLISECONDS), "training continued while paused");
    assertEquals(frozen, epochs.get(), "epochs kept running while paused");

    task.resume();
    assertTrue(finishLatch.await(5, TimeUnit.SECONDS), "training did not resume");
    assertEquals(EPOCHS, epochs.get());
    assertEquals(EPOCHS, result.get().epochsCompleted());
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void stopFinishesWithCompletedEpochsOnly() throws Exception {
    TrainingTask task = newTask(EPOCHS, 4);

    AtomicInteger epochs = new AtomicInteger();
    AtomicBoolean stopped = new AtomicBoolean();
    AtomicInteger finishCount = new AtomicInteger();
    CountDownLatch finishLatch = new CountDownLatch(1);
    AtomicReference<TrainingResult> result = new AtomicReference<>();

    task.onEpoch(epoch -> {
      epochs.incrementAndGet();
      if (epoch.epoch() == 2 && stopped.compareAndSet(false, true)) task.stop();
    });
    task.onFinish(r -> {
      result.set(r);
      finishCount.incrementAndGet();
      finishLatch.countDown();
    });

    task.startAsync();
    assertTrue(finishLatch.await(5, TimeUnit.SECONDS), "training did not stop");

    assertEquals(1, finishCount.get(), "onFinish must be called exactly once");
    assertEquals(2, epochs.get());
    assertEquals(2, result.get().epochsCompleted());
    assertEquals(2, result.get().losses().length, "losses must hold completed epochs only");
  }

  @Test
  @Timeout(10)
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void awaitBlocksUntilAsyncTrainingFinishes() throws Exception {
    TrainingTask task = newTask(EPOCHS, 4);
    AtomicReference<TrainingResult> finished = new AtomicReference<>();
    task.onFinish(finished::set);

    assertThrows(IllegalStateException.class, task::await, "await must reject a task that was not started");

    TrainingResult result = task.startAsync().await();

    assertEquals(EPOCHS, result.epochsCompleted());
    assertSame(result, finished.get(), "await must return after onFinish with the same result");
    assertSame(result, task.await(), "await must keep returning the result");
  }

  @Test
  @Timeout(10)
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void asyncErrorGoesToOnErrorAndAwaitButNotToOnFinish() {
    // batchSize больше датасета: ошибка возникнет уже внутри воркера
    TrainingTask task = newTask(10, 8);
    AtomicBoolean finished = new AtomicBoolean();
    AtomicReference<Throwable> error = new AtomicReference<>();
    task.onFinish(r -> finished.set(true));
    task.onError(error::set);

    task.startAsync();

    IllegalArgumentException thrown = assertThrows(IllegalArgumentException.class, task::await);
    assertSame(thrown, error.get(), "await must rethrow the error given to onError");
    assertFalse(finished.get(), "onFinish must not be called after an error");
  }

  @Test
  @Timeout(10)
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void stoppedTaskCannotBeStartedOrAwaited() {
    TrainingTask task = newTask(EPOCHS, 4);
    task.stop();

    assertThrows(IllegalStateException.class, task::startAsync);
    assertThrows(IllegalStateException.class, task::await);
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  void startCanBeCalledOnlyOnce() throws Exception {
    TrainingTask task = newTask(EPOCHS, 4);
    CountDownLatch finishLatch = new CountDownLatch(1);
    task.onFinish(r -> finishLatch.countDown());

    task.startAsync();
    assertThrows(IllegalStateException.class, task::startAsync);
    assertThrows(IllegalStateException.class, task::start);

    task.stop();
    assertTrue(finishLatch.await(5, TimeUnit.SECONDS));
  }

  @Test
  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  void startRunsSynchronouslyAndReturnsResult() {
    TrainingTask task = newTask(EPOCHS, 4);

    AtomicInteger epochs = new AtomicInteger();
    AtomicReference<TrainingResult> finished = new AtomicReference<>();
    task.onEpoch(epoch -> epochs.incrementAndGet());
    task.onFinish(finished::set);

    TrainingResult result = task.start();

    assertNotNull(result);
    assertEquals(EPOCHS, result.epochsCompleted());
    assertEquals(EPOCHS, epochs.get());
    assertSame(result, finished.get(), "onFinish must receive the returned result");
  }

  @Test
  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  void synchronousStartPropagatesErrorsAndCallsOnError() {
    TrainingTask task = newTask(10, 8);

    AtomicReference<Throwable> error = new AtomicReference<>();
    task.onError(error::set);

    assertThrows(IllegalArgumentException.class, task::start);
    assertInstanceOf(IllegalArgumentException.class, error.get());
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void gradientClippingLimitsUpdateAndLogsWhenDebugEnabled() {
    float maxNorm = 0.01f;

    assertTrue(trainOneClippedStep(maxNorm, true).contains("[grad-clip] epoch 1/1, batch 1/1: norm "));
    assertFalse(trainOneClippedStep(maxNorm, false).contains("[grad-clip]"));
  }

  @Test
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  void warnsOnlyWhenAllWeightsAreZero() {
    NN zeroWeights = NN.create()
      .inputSchema(INPUT_SCHEMA)
      .outputSchema(OUTPUT_SCHEMA)
      .layer(new LayerConfig(8, Activation.SIGMOID))
      .layer(new LayerConfig(1, Activation.LINEAR))
      .build();

    assertTrue(errorOutputOfTaskCreation(zeroWeights).contains("WARNING: all network weights are 0"));
    assertEquals("", errorOutputOfTaskCreation(newNetwork()));
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private static String errorOutputOfTaskCreation(NN nn) {
    TrainingConfig config = TrainingConfig.create()
      .epochs(1)
      .batchSize(4)
      .loss(Loss.MSE)
      .optimizer(new SGD(0.1f))
      .build();

    PrintStream originalErr = System.err;
    ByteArrayOutputStream captured = new ByteArrayOutputStream();
    System.setErr(new PrintStream(captured, true));
    try {
      nn.train(xorDataSet(), config);
    } finally {
      System.setErr(originalErr);
    }
    return captured.toString();
  }

  /**
   * Один шаг SGD с learningRate = 1: сдвиг весов равен градиенту после обрезки.
   *
   * @return всё, что обучение написало в консоль
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private static String trainOneClippedStep(float maxNorm, boolean debug) {
    NN nn = newNetwork();

    TrainingConfig config = TrainingConfig.create()
      .epochs(1)
      .batchSize(4)
      .loss(Loss.MSE)
      .optimizer(new SGD(1f))
      .gradientClipNorm(maxNorm)
      .gradientClipDebug(debug)
      .build();

    List<float[]> before = new ArrayList<>();
    for (Layer layer : nn.layers()) {
      for (FMatrixRMaj param : layer.parameters()) before.add(param.data.clone());
    }

    PrintStream originalOut = System.out;
    ByteArrayOutputStream captured = new ByteArrayOutputStream();
    System.setOut(new PrintStream(captured, true));
    try {
      nn.train(xorDataSet(), config).start();
    } finally {
      System.setOut(originalOut);
    }

    double sumSquares = 0;
    int index = 0;
    for (Layer layer : nn.layers()) {
      for (FMatrixRMaj param : layer.parameters()) {
        float[] old = before.get(index++);
        for (int i = 0; i < old.length; i++) {
          double delta = param.data[i] - old[i];
          sumSquares += delta * delta;
        }
      }
    }
    assertEquals(maxNorm, Math.sqrt(sumSquares), 1e-4, "update norm must equal the clip norm");

    return captured.toString();
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private static TrainingTask newTask(int epochs, int batchSize) {
    TrainingConfig config = TrainingConfig.create()
      .epochs(epochs)
      .batchSize(batchSize)
      .loss(Loss.MSE)
      .optimizer(new SGD(0.1f))
      .build();

    return newNetwork().train(xorDataSet(), config);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private static NN newNetwork() {
    return NN.create()
      .inputSchema(INPUT_SCHEMA)
      .outputSchema(OUTPUT_SCHEMA)
      .layer(new LayerConfig(8, Activation.SIGMOID))
      .layer(new LayerConfig(1, Activation.LINEAR))
      .seed(42)
      .weightInitializer(new XavierNormal())
      .build();
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private static DataSet xorDataSet() {
    return new DataSet(INPUT_SCHEMA, OUTPUT_SCHEMA)
      .add(new float[]{0f, 0f}, new float[]{0f})
      .add(new float[]{0f, 1f}, new float[]{1f})
      .add(new float[]{1f, 0f}, new float[]{1f})
      .add(new float[]{1f, 1f}, new float[]{0f});
  }
}
