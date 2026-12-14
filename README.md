# JavaNeuralNetworkLibrary (JNNL)

Небольшая нейросетевая библиотека на Java: полносвязные (`Dense`) и рекуррентные
(`GRU`, `LSTM`) слои, обучение с обратным распространением ошибки, датасеты, метрики и
бинарная сериализация моделей и данных.

- Чистый Java, без нативных зависимостей.
- Матричные операции — на [EJML](https://ejml.org/) (`float`, `FMatrixRMaj`).
- Модель собирается через builder, обучение запускается синхронно или в отдельном потоке.
- Один файл модели (`.jnnl`) и один файл датасета (`.jnds`).

## Требования

- JDK 25 — версия закреплена в `build.gradle` через toolchain: Gradle сам найдёт
  установленный JDK 25, а если его нет, сборка остановится с ошибкой
- Gradle Wrapper (уже в репозитории)

## Сборка

```bash
# Windows
gradlew.bat build

# Linux / macOS
./gradlew build
```

`build` компилирует библиотеку, прогоняет тесты и собирает артефакты.

### Готовые артефакты

После сборки в `build/libs/` появятся:

| Файл | Что внутри |
| --- | --- |
| `JavaNeuralNetworkLibrary-1.0.jar` | Только классы библиотеки; EJML подключается отдельной зависимостью |
| `JavaNeuralNetworkLibrary-1.0-all.jar` | Библиотека вместе с EJML (работает без внешних зависимостей) |
| `JavaNeuralNetworkLibrary-1.0-sources.jar` | Исходный код библиотеки |
| `JavaNeuralNetworkLibrary-1.0-javadoc.jar` | Javadoc |

Из EJML используются только float-матрицы, поэтому зависимость — `org.ejml:ejml-fdense`
(вместе с `ejml-core`), а не весь `ejml-all`. Лицензия EJML (Apache-2.0) лежит в
`licenses/` и попадает в `-all.jar` в `META-INF/licenses/`.

### Публикация в Maven

```bash
# в build/repo
./gradlew publish

# в локальный ~/.m2
./gradlew publishToMavenLocal
```

Координаты: `dicves.jnnl:JavaNeuralNetworkLibrary:1.0`. Основной артефакт — jar без EJML:
она записана в POM зависимостью и подтянется сама. Fat-jar публикуется рядом с
классификатором `all`.

## Подключение

Самый простой вариант — положить fat-jar в `libs/` проекта:

```groovy
dependencies {
    implementation files('libs/JavaNeuralNetworkLibrary-1.0-all.jar')
}
```

Либо после `publishToMavenLocal` (EJML придёт транзитивно из Maven Central):

```groovy
repositories {
    mavenLocal()
    mavenCentral()
}

dependencies {
    implementation 'dicves.jnnl:JavaNeuralNetworkLibrary:1.0'
}
```

> Fat-jar (`-all`) уже содержит EJML, поэтому отдельно подключать её не нужно.
> Не подключайте `-all.jar` вместе с отдельной зависимостью на EJML: классы задвоятся.

## Быстрый старт: XOR

```java
import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.data.Tensor;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.loss.Loss;
import dicves.jnnl.optimizer.impl.Adam;
import dicves.jnnl.training.TrainingConfig;
import dicves.jnnl.training.result.TrainingResult;
import dicves.jnnl.weight.impl.XavierNormal;

public class XorExample {
    public static void main(String[] args) {
        Schema in = Schema.of("a", "b");
        Schema out = Schema.of("result");

        NN nn = NN.create()
            .seed(42)
            .inputSchema(in)
            .outputSchema(out)
            .layer(LayerConfig.dense(4, Activation.SILU))
            .layer(LayerConfig.dense(1, Activation.LINEAR))
            .weightInitializer(new XavierNormal())
            .build();

        DataSet data = new DataSet(in, out)
            .add(new float[]{0f, 0f}, new float[]{0f})
            .add(new float[]{0f, 1f}, new float[]{1f})
            .add(new float[]{1f, 0f}, new float[]{1f})
            .add(new float[]{1f, 1f}, new float[]{0f});

        TrainingConfig config = TrainingConfig.create()
            .epochs(1000)
            .batchSize(4)
            .loss(Loss.LOG_COSH)
            .optimizer(new Adam(0.01f))
            .build();

        TrainingResult result = nn.train(data, config).start();
        System.out.println("loss: " + result.finalLoss() + " | time: " + result.formattedTime());

        Tensor input = Tensor.withSchema(in)
            .addSample(new float[]{0f, 0f})
            .addSample(new float[]{0f, 1f})
            .addSample(new float[]{1f, 0f})
            .addSample(new float[]{1f, 1f});

        Tensor prediction = nn.predict(input);
        for (int i = 0; i < prediction.sampleCount(); i++) {
            System.out.printf("%.0f XOR %.0f = %.3f%n",
                input.get(i, "a"), input.get(i, "b"), prediction.get(i, "result"));
        }
    }
}
```

## Основные концепции

### Schema

`Schema` — это имена элементов входа или выхода. Имена нужны только для удобного
доступа к значениям; внутри данные хранятся плоским массивом `float`.

```java
Schema input = Schema.of("x", "y", "z");
Schema output = Schema.of("score");

input.elementCount();       // 3
input.indexOf("y");         // 1
input.nameOf(0);            // "x"
```

### Tensor

`Tensor` — вход/выход модели. У тензора есть схема, число семплов и число шагов
в каждом семпле (шаги нужны для последовательностей).

Один шаг на семпл (обычная таблица):

```java
Tensor t = Tensor.withSchema(input)
    .addSample(new float[]{0.1f, 0.2f, 0.3f})
    .addSample(new float[]{0.4f, 0.5f, 0.6f});

t.sampleCount();            // 2
t.stepCount();              // 1
t.get(0, "x");              // 0.1
```

Последовательность:

```java
Tensor sequence = Tensor.withSchema(Schema.of("x"))
    .addStep(new float[]{1f})
    .addStep(new float[]{2f})
    .addStep(new float[]{3f})
    .finishSample();

sequence.stepCount();       // 3
sequence.get(0, 1, "x");    // 2.0 (семпл 0, шаг 1)
```

Сборка шага по имени элемента:

```java
Tensor t = Tensor.withSchema(Schema.of("x", "y"));
t.put("x", 1f).put("y", 2f);
t.finishStep().finishSample();
```

### DataSet

`DataSet` — набор пар «вход → правильный ответ». Один элемент датасета — это
последовательность (для обычных данных длиной в 1 шаг).

```java
Schema in = Schema.of("a", "b");
Schema out = Schema.of("result");

DataSet data = new DataSet(in, out)
    .add(new float[]{0f, 0f}, new float[]{0f})   // один шаг
    .add(new float[]{0f, 1f}, new float[]{1f});
```

Последовательность задаётся по шагам:

```java
data.addSequence(
    new float[][]{{1f}, {2f}, {3f}},   // входы шагов
    new float[][]{{2f}, {3f}, {4f}}    // ответы на каждом шаге
);
```

Если последовательности уже разложены в плоский массив:

```java
data.addFlatSequence(
    new float[]{1f, 2f, 3f},   // steps * inputSchema.elementCount()
    new float[]{2f, 3f, 4f},   // steps * outputSchema.elementCount()
    3
);
```

Несколько датасетов можно склеить, если их схемы совпадают:

```java
DataSet all = new DataSet(in, out).addAll(train).addAll(validation);
```

## Слои

| Конфигурация | Описание |
| --- | --- |
| `LayerConfig.dense(dim, activation)` | Полносвязный слой с указанной активацией |
| `LayerConfig.gru(dim)` | GRU-слой; активации фиксированы (sigmoid + tanh) |
| `LayerConfig.lstm(dim)` | LSTM-слой; активации фиксированы (sigmoid + tanh) |

```java
NN nn = NN.create()
    .inputSchema(Schema.of("x"))
    .outputSchema(Schema.of("y"))
    .layer(LayerConfig.dense(16, Activation.RELU))
    .layer(LayerConfig.gru(8))
    .layer(LayerConfig.dense(1, Activation.LINEAR))
    .build();
```

Размер входа первого слоя берётся из `inputSchema.elementCount()`, а размер
последнего слоя должен совпадать с `outputSchema.elementCount()`.

`build()` бросает `IllegalStateException`, если сеть описана неверно: не задана или
пуста схема, нет ни одного слоя, у слоя размер не больше 0, у dense-слоя нет
активации либо размер последнего слоя не совпадает с выходной схемой.

`GRU` и `LSTM` — рекуррентные слои: они помнят состояние между шагами
последовательности, их можно ставить друг за другом и чередовать с `Dense`.
У `LSTM` кроме скрытого состояния есть состояние ячейки, поэтому он лучше держит
длинные зависимости, но параметров у него примерно на треть больше, чем у `GRU` того же
размера. Инициализатор весов ставит смещение forget-гейта `LSTM` в 1 (остальные
смещения — в 0), чтобы в начале обучения ячейка не забывала своё состояние.

## Активации (`Activation`)

`LINEAR`, `SIGMOID`, `TANH`, `RELU`, `LEAKY_RELU`, `ELU`, `SILU`, `SELU`, `GELU`, `SOFTMAX`.

- на скрытых слоях обычно `RELU`, `SILU`, `GELU`, `TANH`;
- на выходе регрессии — `LINEAR`;
- на выходе бинарной классификации — `SIGMOID`;
- на выходе классификации по нескольким классам — `SOFTMAX`: выходы слоя
  положительны и в сумме дают 1 (для последовательностей — на каждом шаге отдельно).

`SOFTMAX` считается по всей строке сразу, поэтому у него нет поэлементных
`apply`/`derivative` — они бросают `UnsupportedOperationException`.

## Функции потерь (`Loss`)

| Loss | Когда использовать |
| --- | --- |
| `MSE` | Регрессия, сильно штрафует выбросы |
| `MAE` | Регрессия, устойчива к выбросам |
| `LOG_COSH` | Гладкая помесь MSE и MAE |
| `HUBER` | Регрессия / RL с зашумлёнными данными |
| `BINARY_CROSS_ENTROPY` | Бинарная классификация вместе с `SIGMOID` |
| `CATEGORICAL_CROSS_ENTROPY` | Выбор одного класса из многих вместе с `SOFTMAX` |

## Оптимизаторы (`Optimizer`)

```java
new Adam(0.001f);                    // Adam с beta1 = 0.9, beta2 = 0.999
new Adam(0.001f, 0.9f, 0.999f, 1e-8f);
new AdamW(0.001f);                   // Adam + weight decay 0.01
new AdamW(0.001f, 0.05f);            // свой weight decay
new AdamW(0.001f, 0.9f, 0.999f, 1e-8f, 0.05f);
new SGD(0.01f);
```

Adam — хороший выбор по умолчанию, SGD — простой базовый вариант.

`AdamW` — это Adam, который на каждом шаге дополнительно уменьшает веса:
`w -= learningRate * weightDecay * w`. Это регуляризация: сеть меньше подгоняется
под шум в данных. Затухание идёт отдельно от адаптивного шага Adam и применяется
только к матрицам весов, смещения не трогаются. `weightDecay = 0` даёт обычный Adam.

## Инициализаторы весов

`HeNormal`, `HeUniform`, `XavierNormal`, `XavierUniform`.

```java
.weightInitializer(new HeNormal())
```

- `He*` — для `RELU`/`SILU`/`GELU`-сетей;
- `Xavier*` — для `TANH`/`SIGMOID`-сетей.

Если инициализатор не указан, веса остаются нулевыми — для реального обучения
инициализатор лучше задавать всегда. Если все веса сети равны 0, `nn.train(...)`
пишет предупреждение в `System.err`, но обучение не запрещает.

## Обучение

Все настройки обучения, включая функцию потерь и оптимизатор, задаются в
`TrainingConfig`:

```java
TrainingConfig config = TrainingConfig.create()
    .epochs(100)
    .batchSize(32)
    .loss(Loss.MSE)
    .optimizer(new Adam(0.001f))
    .build();

TrainingResult result = nn.train(data, config).start();
```

Схемы датасета должны совпадать со схемами сети (те же имена элементов в том же
порядке), иначе `nn.train(...)` бросает `IllegalArgumentException`.

`epochs`, `batchSize`, `loss` и `optimizer` обязательны. Необязательные параметры:

```java
TrainingConfig config = TrainingConfig.create()
    .epochs(100)
    .batchSize(32)
    .shuffle(false)     // по умолчанию true
    .tbpttSteps(50)     // по умолчанию 0
    .loss(Loss.MSE)
    .optimizer(new Adam(0.001f))
    .build();
```

### Gradient clipping

```java
TrainingConfig config = TrainingConfig.create()
    .epochs(100)
    .batchSize(32)
    .loss(Loss.MSE)
    .optimizer(new Adam(0.001f))
    .gradientClipNorm(1f)       // по умолчанию 0 — выключено
    .gradientClipDebug(true)    // по умолчанию false
    .build();
```

Обрезка идёт по общей L2-норме градиентов всех параметров сети: если норма больше
`gradientClipNorm`, градиенты умножаются на `gradientClipNorm / norm` перед шагом
оптимизатора. С `gradientClipDebug(true)` каждая обрезка пишется в консоль:

```
[grad-clip] epoch 3/100, batch 2/8: norm 14.2731 -> 1.00000 (scale 0.0700619)
```

Для длинных последовательностей через `tbpttSteps` включается truncated BPTT:

- `tbpttSteps = 0` — каждая последовательность идёт в батч целиком;
- `tbpttSteps > 0` — последовательности режутся на куски по `tbpttSteps` шагов,
  состояние рекуррентных слоёв переходит в следующий кусок.

### Результат обучения

```java
TrainingResult result = nn.train(data, config).start();

result.startLoss();       // loss на первой эпохе
result.finalLoss();       // loss на последней завершённой эпохе
result.minLoss();
result.maxLoss();
result.losses();          // loss по завершённым эпохам (длина = epochsCompleted)
result.epochsCompleted();
result.trainingTime();    // миллисекунды
result.formattedTime();   // "22m 15s 200ms"
result.EPS();             // эпох в секунду (float: у долгих эпох меньше 1)
```

### Обучение в отдельном потоке

```java
TrainingTask task = nn.train(data, config);

task.onEpoch(epoch -> System.out.printf(
    "epoch %d/%d, loss = %.6f, %d ms%n",
    epoch.epoch(), epoch.totalEpochs(), epoch.loss(), epoch.time()));

task.onFinish(result -> System.out.println("done in " + result.formattedTime()));
task.onError(Throwable::printStackTrace);

task.startAsync();

// task.pause();
// task.resume();
// task.stop();

TrainingResult result = task.await();   // дождаться конца обучения
```

`start()` выполняет обучение в текущем потоке и возвращает результат.
`startAsync()` — в отдельном потоке; коллбеки вызываются в потоке воркера.
Остановка на паузе/стопе происходит на границе батча, неполная эпоха не засчитывается.

Воркер — daemon-поток и сам JVM не удерживает: если после `startAsync()` программе
больше нечего делать, она завершится, не дождавшись обучения. `await()` блокирует
текущий поток до конца обучения (в том числе после `stop()`), возвращает тот же
результат, что получает `onFinish`, а если обучение упало — бросает его ошибку.

## Предсказание

```java
Tensor input = Tensor.withSchema(in)
    .addSample(new float[]{0.1f, 0.2f});

Tensor output = nn.predict(input);
float value = output.get(0, 0, "result");
```

Для рекуррентных сетей состояние сохраняется между вызовами `predict`.
Перед новой независимой последовательностью его нужно сбросить:

```java
nn.resetState();
Tensor output = nn.predict(sequence);
```

Ответ для последовательности содержит шаг на каждый входной шаг:

```java
for (int step = 0; step < output.stepCount(); step++) {
    System.out.println(output.get(0, step, "y"));
}
```

## Сохранение и загрузка

### Модель (`.jnnl`)

```java
import dicves.jnnl.serialization.ModelFormat;
import dicves.jnnl.serialization.impl.BinaryModelFormat;
import java.nio.file.Path;

ModelFormat format = new BinaryModelFormat();
format.save(nn, Path.of("model.jnnl"));

NN loaded = format.load(Path.of("model.jnnl"));
Tensor prediction = loaded.predict(input);
```

Формат хранит схемы, типы слоёв, активации и все матрицы весов.

### Датасет (`.jnds`)

```java
import dicves.jnnl.serialization.DataSetFormat;
import dicves.jnnl.serialization.impl.BinaryDataSetFormat;

DataSetFormat format = new BinaryDataSetFormat();
format.save(data, Path.of("data.jnds"));

DataSet loaded = format.load(Path.of("data.jnds"));

// Склеить несколько файлов в один датасет
DataSet merged = format.loadAll(Path.of("a.jnds"), Path.of("b.jnds"));

// Склеить и сразу сохранить
format.merge(Path.of("all.jnds"), Path.of("a.jnds"), Path.of("b.jnds"));
```

## Полезные методы `NN`

```java
nn.inputSchema();
nn.outputSchema();
nn.layers();
nn.parameterCount();     // общее число обучаемых параметров
```

## Структура пакетов

| Пакет | Содержимое |
| --- | --- |
| `dicves.jnnl` | `NN` и его builder |
| `dicves.jnnl.data` | `Schema`, `Tensor`, `DataSet` |
| `dicves.jnnl.layer` | `Layer`, `LayerConfig`, `LayerType` |
| `dicves.jnnl.layer.impl` | `Dense`, `GRU`, `LSTM` |
| `dicves.jnnl.activation` | `Activation` |
| `dicves.jnnl.loss` | `Loss` |
| `dicves.jnnl.optimizer` | `Optimizer`, `Adam`, `AdamW`, `SGD` |
| `dicves.jnnl.weight` | `WeightInitializer` и реализации |
| `dicves.jnnl.training` | `TrainingConfig`, `TrainingTask`, результаты |
| `dicves.jnnl.serialization` | форматы сохранения модели и датасета |

## Лицензия

Библиотека распространяется под лицензией MIT — см. [LICENSE](LICENSE).

Fat-jar (`-all`) дополнительно содержит EJML под Apache License 2.0: её текст и
список упакованных модулей лежат в [licenses/](licenses) и в `META-INF/licenses/`
внутри jar.

## Пример: бинарная классификация

```java
NN nn = NN.create()
    .seed(1)
    .inputSchema(Schema.of("x1", "x2"))
    .outputSchema(Schema.of("probability"))
    .layer(LayerConfig.dense(8, Activation.TANH))
    .layer(LayerConfig.dense(1, Activation.SIGMOID))
    .weightInitializer(new HeNormal())
    .build();

DataSet data = new DataSet(nn.inputSchema(), nn.outputSchema())
    .add(new float[]{0f, 0f}, new float[]{0f})
    .add(new float[]{1f, 1f}, new float[]{1f});

TrainingConfig config = TrainingConfig.create()
    .epochs(200)
    .batchSize(2)
    .loss(Loss.BINARY_CROSS_ENTROPY)
    .optimizer(new Adam(0.001f))
    .build();

nn.train(data, config).start();
```

## Пример: последовательность с GRU

```java
Schema in = Schema.of("x");
Schema out = Schema.of("y");

NN nn = NN.create()
    .seed(7)
    .inputSchema(in)
    .outputSchema(out)
    .layer(LayerConfig.gru(8))
    .layer(LayerConfig.dense(1, Activation.LINEAR))
    .weightInitializer(new XavierNormal())
    .build();

DataSet data = new DataSet(in, out);
data.addSequence(
    new float[][]{{1f}, {2f}, {3f}, {4f}, {5f}},
    new float[][]{{2f}, {3f}, {4f}, {5f}, {6f}}
);

TrainingConfig config = TrainingConfig.create()
    .epochs(100)
    .batchSize(1)
    .loss(Loss.MSE)
    .optimizer(new Adam(0.01f))
    .build();

nn.train(data, config).start();

Tensor input = Tensor.withSchema(in)
    .addStep(new float[]{1f})
    .addStep(new float[]{2f})
    .addStep(new float[]{3f})
    .finishSample();

nn.resetState();
Tensor prediction = nn.predict(input);

for (int step = 0; step < prediction.stepCount(); step++) {
    System.out.println(prediction.get(0, step, "y"));
}
```

С LSTM всё то же самое, меняется только слой: `.layer(LayerConfig.lstm(8))`.
