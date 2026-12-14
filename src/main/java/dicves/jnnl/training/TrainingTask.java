package dicves.jnnl.training;

import dicves.jnnl.data.DataSet;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.Optimizer;
import dicves.jnnl.training.result.EpochResult;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;
import org.ejml.dense.row.CommonOps_FDRM;

import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

// created by github.com/dicves-recode
// 2026 30 нояб.
public class TrainingTask {

  private final DataSet dataSet;
  private final TrainingConfig config;
  private final Layer[] layers;
  private final Loss loss;
  private final Optimizer optimizer;
  private final FMatrixRMaj lossGradBuffer;
  private final Random random;
  private final int batchSteps;

  private volatile Consumer<EpochResult> onEpoch;
  private volatile Consumer<TrainingResult> onFinish;
  private volatile Consumer<Throwable> onError;

  // Управление воркером
  private final Object monitor = new Object();
  private final AtomicBoolean started = new AtomicBoolean(false);
  private volatile boolean paused;
  private volatile boolean stopped;
  // Завершается вместе с обучением: результатом или ошибкой
  private final CompletableFuture<TrainingResult> completion = new CompletableFuture<>();

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public TrainingTask(
    DataSet dataSet,
    TrainingConfig config,
    Layer[] layers,
    int outputDim,
    Random random
  ) {
    this.random = Objects.requireNonNull(random, "random");
    this.dataSet = Objects.requireNonNull(dataSet, "dataSet");
    this.config = Objects.requireNonNull(config, "config");
    this.layers = Objects.requireNonNull(layers, "layers");
    this.loss = config.loss();
    this.optimizer = config.optimizer();
    this.batchSteps = dataSet.batchSteps(config.tbpttSteps());
    this.lossGradBuffer = new FMatrixRMaj(config.batchSize() * batchSteps, outputDim);

    warnIfAllWeightsZero();
    prepareTraining();
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private void warnIfAllWeightsZero() {
    boolean hasParameters = false;

    for (Layer layer : layers) {
      for (FMatrixRMaj param : layer.parameters()) {
        int count = param.getNumElements();
        for (int i = 0; i < count; i++) {
          if (param.data[i] != 0f) return;
        }
        hasParameters |= count > 0;
      }
    }

    if (hasParameters) {
      System.err.println("[jnnl] WARNING: all network weights are 0, training will most likely not converge. "
        + "Set a weight initializer via NN.Builder.weightInitializer(...)");
    }
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private void prepareTraining() {
    for (int i = 0; i < layers.length; i++) {
      // вход первого слоя — данные батча, градиент по ним никому не нужен
      layers[i].setInputGradientRequired(i > 0);
      layers[i].initTrainingBuffers(config.batchSize(), batchSteps);
    }
    optimizer.init(layers);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private TrainingResult train() {
    float[] losses = new float[config.epochs()];
    long totalStart = System.currentTimeMillis();
    int completedEpochs = 0;

    for (int epoch = 1; epoch <= config.epochs(); epoch++) {
      if (!awaitResume()) break;

      long epochStart = System.currentTimeMillis();
      List<DataSet.Batch> batches = dataSet.createBatches(
        config.batchSize(), config.tbpttSteps(), config.shuffle(), random);
      float lossSum = 0f;
      boolean interrupted = false;
      int batchNumber = 0;

      for (DataSet.Batch batch : batches) {
        if (!awaitResume()) {
          interrupted = true;
          break;
        }
        lossSum += trainStep(batch, epoch, ++batchNumber, batches.size());
      }

      // Остановка посреди эпохи: неполную эпоху не засчитываем.
      if (interrupted) break;

      float avgLoss = lossSum / batches.size();
      long epochTime = System.currentTimeMillis() - epochStart;
      losses[completedEpochs++] = avgLoss;

      Consumer<EpochResult> listener = onEpoch;
      if (listener != null) listener.accept(new EpochResult(epoch, config.epochs(), epochTime, avgLoss));
    }

    long totalTime = System.currentTimeMillis() - totalStart;
    return TrainingResult.of(losses, totalTime, completedEpochs);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private float trainStep(DataSet.Batch batch, int epoch, int batchNumber, int batchCount) {
    FMatrixRMaj y = batch.y();

    // 1. Прямой проход (forward)
    FMatrixRMaj out = batch.x();
    for (Layer layer : layers) {
      layer.resetTrainingState(batch.resets());
      out = layer.forward(out);
    }

    // 2. Ошибка и стартовый градиент dA
    float currentLoss = loss.compute(out, y);
    loss.gradient(out, y, lossGradBuffer);

    // 3. Обратный проход (backward)
    FMatrixRMaj grad = lossGradBuffer;
    for (int i = layers.length - 1; i >= 0; i--) {
      grad = layers[i].backward(grad);
    }

    // 4. Обрезка градиента
    if (config.gradientClipNorm() > 0f) {
      clipGradients(epoch, batchNumber, batchCount);
    }

    // 5. Шаг оптимизатора (обновление весов)
    optimizer.step(layers);

    return currentLoss;
  }

  /**
   * Обрезка по общей L2-норме градиентов всех параметров сети.
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  private void clipGradients(int epoch, int batchNumber, int batchCount) {
    float maxNorm = config.gradientClipNorm();

    double sumSquares = 0;
    for (Layer layer : layers) {
      for (FMatrixRMaj grad : layer.gradients()) {
        int count = grad.getNumElements();
        for (int i = 0; i < count; i++) {
          sumSquares += (double) grad.data[i] * grad.data[i];
        }
      }
    }
    double norm = Math.sqrt(sumSquares);

    // NaN и Infinity масштабированием не исправить
    if (!Double.isFinite(norm)) {
      if (config.gradientClipDebug()) {
        System.out.printf("[grad-clip] epoch %d/%d, batch %d/%d: norm is %s, not clipped%n",
          epoch, config.epochs(), batchNumber, batchCount, norm);
      }
      return;
    }
    if (norm <= maxNorm) return;

    float scale = (float) (maxNorm / norm);
    for (Layer layer : layers) {
      for (FMatrixRMaj grad : layer.gradients()) {
        CommonOps_FDRM.scale(scale, grad);
      }
    }

    if (config.gradientClipDebug()) {
      System.out.printf("[grad-clip] epoch %d/%d, batch %d/%d: norm %.6g -> %.6g (scale %.6g)%n",
        epoch, config.epochs(), batchNumber, batchCount, norm, maxNorm, scale);
    }
  }

  /**
   * Запускает обучение в текущем потоке и возвращает результат по его завершении.
   * Коллбеки {@link #onEpoch(Consumer)} и {@link #onFinish(Consumer)} вызываются
   * в этом же потоке. При ошибке вызывается {@link #onError(Consumer)}, а исключение
   * пробрасывается дальше.
   *
   * @throws IllegalStateException если задача уже запускалась или была остановлена
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public TrainingResult start() {
    begin();

    try {
      TrainingResult result = train();
      notifyFinish(result);
      completion.complete(result);
      return result;
    } catch (RuntimeException | Error error) {
      try {
        notifyError(error);
      } finally {
        completion.completeExceptionally(error);
      }
      throw error;
    }
  }

  /**
   * Запускает обучение в отдельном потоке. Коллбеки вызываются в потоке воркера.
   * Вызывается один раз.
   *
   * <p>Воркер — daemon-поток: он не удерживает JVM, поэтому если программе больше
   * нечего делать, конца обучения нужно дождаться через {@link #await()}.</p>
   *
   * @return эта задача для цепочки вызовов
   * @throws IllegalStateException если задача уже запускалась или была остановлена
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public TrainingTask startAsync() {
    begin();

    Thread thread = new Thread(() -> {
      try {
        TrainingResult result = train();
        notifyFinish(result);
        completion.complete(result);
      } catch (Throwable error) {
        try {
          if (!notifyError(error)) error.printStackTrace();
        } finally {
          completion.completeExceptionally(error);
        }
      }
    }, "jnnl-training-worker");
    thread.setDaemon(true);
    thread.start();

    return this;
  }

  /**
   * Блокирует текущий поток, пока запущенное обучение не закончится: дойдёт до
   * последней эпохи, будет остановлено через {@link #stop()} или упадёт с ошибкой.
   * Возвращается после коллбеков {@link #onFinish(Consumer)} и {@link #onError(Consumer)}.
   * Пауза обучение не завершает: на паузе ожидание продолжается.
   *
   * @return тот же результат, что получает {@link #onFinish(Consumer)}
   * @throws IllegalStateException если задача ещё не запускалась
   * @throws InterruptedException  если ожидающий поток прервали; обучение при этом продолжается
   * @throws RuntimeException      ошибка, с которой упало обучение или коллбек {@code onFinish}
   */
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
  public TrainingResult await() throws InterruptedException {
    if (!started.get()) {
      throw new IllegalStateException("Training task has not been started");
    }

    try {
      return completion.get();
    } catch (ExecutionException e) {
      // train() и коллбеки бросают только непроверяемые исключения
      if (e.getCause() instanceof Error error) throw error;
      if (e.getCause() instanceof RuntimeException error) throw error;
      throw new IllegalStateException(e.getCause());
    }
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private void begin() {
    // остановленная задача не считается запущенной, иначе await() ждал бы её вечно
    if (stopped) {
      throw new IllegalStateException("Training task has been stopped");
    }
    if (!started.compareAndSet(false, true)) {
      throw new IllegalStateException("Training task has already been started");
    }
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  private void notifyFinish(TrainingResult result) {
    Consumer<TrainingResult> listener = onFinish;
    if (listener != null) listener.accept(result);
  }

  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = false)
  private boolean notifyError(Throwable error) {
    Consumer<Throwable> listener = onError;
    if (listener == null) return false;
    listener.accept(error);
    return true;
  }

  /**
   * Ставит обучение на паузу. Воркер останавливается на границе батча,
   * текущая неполная эпоха не засчитывается.
   */
  public void pause() {
    synchronized (monitor) {
      if (stopped) return;
      paused = true;
    }
  }

  /**
   * Возобновляет обучение после {@link #pause()}, продолжая с той же эпохи.
   */
  public void resume() {
    synchronized (monitor) {
      if (stopped) return;
      paused = false;
      monitor.notifyAll();
    }
  }

  /**
   * Останавливает обучение. После остановки {@link #onFinish(Consumer)} получает
   * {@link TrainingResult} с числом полностью завершённых эпох (может быть 0).
   */
  public void stop() {
    synchronized (monitor) {
      stopped = true;
      paused = false;
      monitor.notifyAll();
    }
  }

  public void onEpoch(Consumer<EpochResult> onEpoch) {
    this.onEpoch = onEpoch;
  }

  public void onFinish(Consumer<TrainingResult> onFinish) {
    this.onFinish = onFinish;
  }

  public void onError(Consumer<Throwable> onError) {
    this.onError = onError;
  }

  /**
   * Блокирует воркер, пока задача на паузе.
   *
   * @return {@code false}, если обучение было остановлено
   */
  private boolean awaitResume() {
    if (!paused && !stopped) return !stopped;

    synchronized (monitor) {
      while (paused && !stopped) {
        try {
          monitor.wait();
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          stopped = true;
          return false;
        }
      }
      return !stopped;
    }
  }
}
