// created by github.com/dicves-recode
// 2026 14 дек.

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.data.Tensor;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.impl.AdamW;
import dicves.jnnl.serialization.DataSetFormat;
import dicves.jnnl.serialization.ModelFormat;
import dicves.jnnl.serialization.impl.BinaryDataSetFormat;
import dicves.jnnl.serialization.impl.BinaryModelFormat;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.training.TrainingTask;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.utility.WithSupport;
import dicves.jnnl.weight.impl.HeNormal;
import languagemodel.Vocab;

// Языковая модель от начала до конца: словарь -> датасет -> обучение -> ответы на промпты.
// Обученная модель лежит в modelPath и при следующем запуске загружается оттуда;
// чтобы обучить заново (например, после правки примеров), удалите этот файл.

ModelFormat modelFormat = new BinaryModelFormat();
DataSetFormat dataSetFormat = new BinaryDataSetFormat();

// всё, что программа создаёт, лежит в test-output (папка под .gitignore)
Path outputPath = Path.of("test-output");
Path modelPath = outputPath.resolve("lm.jnnl");
Path dataSetPath = outputPath.resolve("dataset.jnds");

// Исходные данные: словарь и примеры — все остальные *.txt из dataPath и вложенных папок.
// Один файл примера — один ответ: промпты по одному на строку, строка "---", затем ответ.
// Если строк "---" две, между ними мысли: модель "проговаривает" их перед ответом.
Path dataPath = Path.of("data");
Path vocabPath = dataPath.resolve("vocab.txt");

Vocab vocab = null;
DataSet dataSet = null;
// доля шагов датасета, на которых у сети есть правильный ответ
float answerShare;
NN nn = null;

int epochs = 2000;
// обучение заканчивается раньше, как только loss на токен ответа опустится до этого значения
float targetLoss = 0.05f;
float learningRate = 0.001f;
// обрезка градиента по общей норме: без неё loss у LSTM временами подскакивает
float gradientClipNorm = 1f;
int logEveryEpochs = 1;

boolean resetEveryReply = true;
int maxReplyTokens = 500;
// ;) set to 0 to off
int additionalDelayEveryToken = 0;

String linePromt = " > ";
// мысли модели печатаются отдельным блоком перед ответом: с этого начинается каждая их строка
String thinkingLinePrefix = " | ";

@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
void main() {
  loadVocab();

  if (!loadModel()) {
    makeDataSet();
    train();
    saveModel();
  }

  String line;
  while ((line = IO.readln(linePromt)) != null) {
    if (line.startsWith("/quit") || line.startsWith("/exit")) System.exit(0);
    try {
      reply(line);
    } catch (IllegalArgumentException e) {
      // в промпте символ, которого нет в словаре
      IO.println(e.getMessage());
    }
  }
}

void loadVocab() {
  try {
    vocab = Vocab.load(vocabPath);
  } catch (IOException e) {
    throw new RuntimeException(e);
  }
}

@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
boolean loadModel() {
  try {
    nn = modelFormat.load(modelPath);
  } catch (IOException e) {
    IO.println(e.getMessage());
  }

  // входы и выходы модели — токены словаря, на котором она училась; с другим словарём она бесполезна
  if (nn != null && !nn.inputSchema().elementNames().equals(vocab.tokens())) {
    IO.println(modelPath + " was trained with another vocab, training again");
    nn = null;
  }

  return nn != null;
}

/**
 * @param tokens           {@code <user_start_msg> промпт <user_end_msg> <model_start_msg> ответ <model_end_msg>};
 *                         если у примера есть мысли, перед {@code <model_start_msg>} идёт
 *                         {@code <model_start_thinking> мысли <model_end_thinking>}
 * @param firstTrainedStep первый шаг, на котором у сети есть правильный ответ
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
record Sequence(List<String> tokens, int firstTrainedStep) {}

@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
void makeDataSet() {
  try {
    encode(readSequences());
    // сохраняется до обучения: если в outputPath писать нельзя, это выяснится сразу, а не после него
    Files.createDirectories(outputPath);
    dataSetFormat.save(dataSet, dataSetPath);
  } catch (IOException e) {
    throw new UncheckedIOException(e);
  }
}

/**
 * Каждый промпт каждого примера становится отдельной последовательностью с ответом этого примера.
 *
 * @throws IllegalArgumentException если пример записан неверно или в нём есть символ не из словаря
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
List<Sequence> readSequences() throws IOException {
  List<Path> files;
  try (Stream<Path> stream = Files.walk(dataPath)) {
    files = stream.filter(file -> file.toString().endsWith(".txt") && !file.equals(vocabPath)).sorted().toList();
  }

  List<Sequence> sequences = new ArrayList<>();
  // один и тот же промпт с двумя разными ответами выучить нельзя
  Set<String> seenPrompts = new HashSet<>();

  for (Path file : files) {
    try {
      // readAllLines сам убирает \r\n, так что в тексте переносы строк — всегда \n
      String text = Files.readAllLines(file).stream().map(String::stripTrailing).collect(Collectors.joining("\n"));
      // разделы файла: промпты, мысли (их может не быть), ответ
      String[] parts = text.split("(?m)^---$", -1);
      if (parts.length != 2 && parts.length != 3) {
        throw new IllegalArgumentException(
          "строк --- должно быть одна (промпты, ответ) или две (промпты, мысли, ответ), а их " + (parts.length - 1));
      }

      List<String> prompts = parts[0].lines().map(String::strip).filter(p -> !p.isEmpty()).toList();
      String replyText = parts[parts.length - 1].strip();
      if (prompts.isEmpty() || replyText.isEmpty()) {
        throw new IllegalArgumentException("нужен хотя бы один промпт и непустой ответ");
      }

      List<String> thoughts = vocab.tokenize(parts.length == 3 ? parts[1].strip() : "");
      List<String> reply = vocab.tokenize(replyText);
      for (String prompt : prompts) {
        if (!seenPrompts.add(prompt)) throw new IllegalArgumentException("промпт уже был раньше: " + prompt);

        List<String> tokens = new ArrayList<>();
        tokens.add(Vocab.USER_START_MSG);
        tokens.addAll(vocab.tokenize(prompt));
        tokens.add(Vocab.USER_END_MSG);
        // Сеть учится только с шага "вход <user_end_msg>": угадывать следующий токен промпта ей
        // не нужно, промпт всегда пишет пользователь. А вот думать перед ответом или отвечать
        // сразу, она решает сама — этим первым токеном после промпта
        int firstTrainedStep = tokens.size() - 1;
        if (!thoughts.isEmpty()) {
          tokens.add(Vocab.MODEL_START_THINKING);
          tokens.addAll(thoughts);
          tokens.add(Vocab.MODEL_END_THINKING);
        }
        tokens.add(Vocab.MODEL_START_MSG);
        tokens.addAll(reply);
        tokens.add(Vocab.MODEL_END_MSG);

        sequences.add(new Sequence(tokens, firstTrainedStep));
      }
    } catch (IllegalArgumentException e) {
      throw new IllegalArgumentException(file + ": " + e.getMessage(), e);
    }
  }

  if (sequences.isEmpty()) {
    throw new IllegalArgumentException("В " + dataPath.toAbsolutePath() + " нет ни одного примера *.txt");
  }
  IO.println("examples: " + files.size() + " files, " + sequences.size() + " prompts");
  return sequences;
}

/**
 * Вход шага t — токен t, правильный ответ — токен t + 1, поэтому шагов на один меньше, чем токенов.
 * Шаг без правильного ответа — это ответ из одних нулей: ошибка и градиент на нём равны нулю,
 * сеть на нём ничему не учится. Так записаны шаги промпта и пустые шаги, которыми все
 * последовательности добиваются до самой длинной (у них и вход нулевой).
 */
@WithSupport(model = "Claude Fable 5.2", onlyEdited = false)
void encode(List<Sequence> sequences) {
  int steps = sequences.stream().mapToInt(sequence -> sequence.tokens().size()).max().orElseThrow() - 1;
  int trainedSteps = 0;

  Schema schema = Schema.of(vocab.tokens());
  dataSet = new DataSet(schema, schema);

  for (Sequence sequence : sequences) {
    List<String> tokens = sequence.tokens();
    float[][] inputs = new float[steps][vocab.size()];
    float[][] targets = new float[steps][vocab.size()];

    for (int step = 0; step < tokens.size() - 1; step++) {
      inputs[step] = vocab.oneHot(tokens.get(step));
      if (step >= sequence.firstTrainedStep()) {
        targets[step] = vocab.oneHot(tokens.get(step + 1));
        trainedSteps++;
      }
    }

    dataSet.addSequence(inputs, targets);
  }

  answerShare = (float) trainedSteps / (sequences.size() * steps);
  IO.println("dataset: " + sequences.size() + " sequences of " + steps + " steps, "
    + trainedSteps + " steps with an answer");
}

@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
void train() {
  // словарь — это схема датасета: размер входа и выхода сети равен числу токенов
  nn = NN.create().seed(42)
    .inputSchema(dataSet.inputSchema())
    .outputSchema(dataSet.outputSchema())
    .layer(LayerConfig.lstm(48))
    .layer(LayerConfig.lstm(32))
    .layer(LayerConfig.lstm(24))
    .layer(LayerConfig.dense(vocab.size(), Activation.SOFTMAX))
    .weightInitializer(new HeNormal())
    .build();

  TrainingConfig config = TrainingConfig.create()
    .epochs(epochs)
    .batchSize(1)
    .loss(Loss.CATEGORICAL_CROSS_ENTROPY)
    .optimizer(new AdamW(learningRate))
    .gradientClipNorm(gradientClipNorm)
    .build();

  TrainingTask task = nn.train(dataSet, config);
  task.onEpoch(e -> {
    // loss из обучения усреднён по всем шагам, а правильный ответ есть только на части из них;
    // деление на долю таких шагов даёт среднюю ошибку на токен ответа
    float loss = e.loss() / answerShare;
    boolean reached = targetLoss > 0 ? loss <= targetLoss : false;

    if (e.epoch() % logEveryEpochs == 0 || reached) {
      IO.println(String.format(Locale.ROOT, "epoch %d/%d  loss %.5f  %d ms/epoch",
        e.epoch(), e.totalEpochs(), loss, e.time()));
    }
    if (reached) task.stop();
  });

  IO.println("training " + nn.parameterCount() + " parameters: up to " + epochs
    + " epochs or until loss " + targetLoss);
  TrainingResult result = task.start();
  IO.println("trained " + result.epochsCompleted() + " epochs in " + result.formattedTime());
}

void saveModel() {
  try {
    modelFormat.save(nn, modelPath);
  } catch (IOException e) {
    IO.println(e.getMessage());
  }
}

@WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
void reply(String promt) {
  if (resetEveryReply)
    nn.resetState();

  List<String> prompt = new ArrayList<>(vocab.tokenize(promt));
  prompt.addFirst(Vocab.USER_START_MSG);
  prompt.addLast(Vocab.USER_END_MSG);

  long start = System.nanoTime();
  int count = 0;
  boolean thinking = false;

  // первый токен сети — ответ на последний шаг промпта: <model_start_thinking> или <model_start_msg>
  String token = nextToken(prompt);

  while (!token.equals(Vocab.MODEL_END_MSG) && count < maxReplyTokens) {
    switch (token) {
      case Vocab.MODEL_START_THINKING -> {
        thinking = true;
        IO.print("thinking:\n" + thinkingLinePrefix);
      }
      case Vocab.MODEL_END_THINKING -> {
        thinking = false;
        IO.print("\n\n");
      }
      case Vocab.MODEL_START_MSG -> {}
      // мысли идут тем же потоком токенов, что и ответ: на экране их отличает префикс каждой строки
      default -> IO.print(thinking ? token.replace("\n", "\n" + thinkingLinePrefix) : token);
    }
    count++;

    waitIfNeed();
    token = nextToken(List.of(token));
  }

  double seconds = (System.nanoTime() - start) / 1e9;
  double tps = seconds > 0 ? count / seconds : 0;

  String stats = String.format("%d tokens in %.1f. ~%.1f tps", count, seconds, tps);

  if (!token.equals(Vocab.MODEL_END_MSG)) {
    stats += "\n stopped: limit of " + maxReplyTokens + " tokens";
  }

  IO.println();
  IO.println(stats);
}

String nextToken(List<String> tokens) {
  Tensor input = Tensor.withSchema(nn.inputSchema());
  for (String token : tokens) input.addStep(vocab.oneHot(token));
  input.finishSample();

  Tensor output = nn.predict(input);
  int last = output.stepCount() - 1;

  int best = 0;
  for (int i = 1; i < vocab.size(); i++) {
    if (output.get(0, last, i) > output.get(0, last, best)) best = i;
  }
  return vocab.token(best);
}

void waitIfNeed() {
  if (additionalDelayEveryToken == 0) {
    return;
  }

  try {
    Thread.sleep(additionalDelayEveryToken);
  } catch (InterruptedException e) {
    IO.println(e.getMessage());
  }
}