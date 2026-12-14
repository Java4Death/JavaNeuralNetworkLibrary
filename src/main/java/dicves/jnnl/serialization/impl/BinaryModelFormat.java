package dicves.jnnl.serialization.impl;

import dicves.jnnl.NN;
import dicves.jnnl.activation.Activation;
import dicves.jnnl.data.Schema;
import dicves.jnnl.layer.Layer;
import dicves.jnnl.layer.LayerConfig;
import dicves.jnnl.layer.impl.Dense;
import dicves.jnnl.layer.impl.GRU;
import dicves.jnnl.layer.impl.LSTM;
import dicves.jnnl.serialization.ModelFormat;
import dicves.jnnl.utility.WithSupport;
import org.ejml.data.FMatrixRMaj;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

// created by github.com/dicves-recode
// 2026 3 дек.
@WithSupport(model = "Claude Sonnet 4.5 (latest)", onlyEdited = false)
public class BinaryModelFormat implements ModelFormat {
  private static final int VERSION = 3;
  // Структура сохранения (.jnnl), поля в порядке записи:
  // VERSION = 3
  // magic (0x4A4E4E4C)        int    "JNNL" в hex
  // version (3)               int    VERSION
  // schema.elementCount()     int    количество имён входной схемы (inputSchema)
  // schema.elementName()      UTF    × elementCount
  //                                  (в VERSION = 1 перед elementCount шёл int sampleCount)
  // outputSchema              ...    та же структура, что и inputSchema
  // layerCount                int    количество слоёв
  // layer                     ...    layerCount раз, структура ниже
  //   type                    UTF    "Dense" | "GRU" | "LSTM"
  //                                  ("LSTM" добавлен без смены VERSION: структура файла та же)
  //   activation              UTF    Activation.name(), только для "Dense"
  //   paramCount              int    количество матриц параметров
  //                                  (до VERSION = 3 не писался, у "Dense" их всегда 2)
  //   params                  Matrix × paramCount, в порядке Layer.parameters():
  //                                  "Dense" — W, b; "GRU" — W, U, bW, bU; "LSTM" — W, U, b
  // Matrix                    ...
  //   numRows                 int
  //   numCols                 int
  //   data                    float  × numRows * numCols (row-major)
  // UTF — DataOutputStream.writeUTF: 2 байта длины + modified UTF-8.
  private static final int MAGIC = 0x4A4E4E4C; // "JNNL" в hex

  @Override
  @WithSupport(model = "DeepSeek V4.1 Flash 1017", onlyEdited = true)
  public void save(NN model, Path path) throws IOException {
    try (DataOutputStream out = new DataOutputStream(
      new BufferedOutputStream(Files.newOutputStream(path)))) {

      // Header
      out.writeInt(MAGIC);
      out.writeInt(VERSION);

      // Schemas
      writeSchema(out, model.inputSchema());
      writeSchema(out, model.outputSchema());

      // Layers
      Layer[] layers = model.layers();
      out.writeInt(layers.length);
      for (Layer layer : layers) {
        writeLayer(out, layer);
      }
    }
  }

  @Override
  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  public NN load(Path path) throws IOException {
    try (DataInputStream in = new DataInputStream(
      new BufferedInputStream(Files.newInputStream(path)))) {

      // Header
      int magic = in.readInt();
      if (magic != MAGIC) {
        throw new IOException("Invalid file format (bad magic number)");
      }

      int version = in.readInt();
      if (version < 1 || version > VERSION) {
        throw new IOException("Unsupported version: " + version);
      }

      // Schemas
      Schema inputSchema = readSchema(in, version);
      Schema outputSchema = readSchema(in, version);

      // Layers
      int layerCount = in.readInt();
      List<LayerConfig> layerConfigs = new ArrayList<>(layerCount);
      List<FMatrixRMaj[]> layerWeights = new ArrayList<>(layerCount);

      for (int i = 0; i < layerCount; i++) {
        LayerData data = readLayer(in, version);
        layerConfigs.add(data.config);
        layerWeights.add(data.params);
      }

      // Создаём модель и загружаем веса
      NN.Builder builder = NN.create()
        .inputSchema(inputSchema)
        .outputSchema(outputSchema);

      for (LayerConfig config : layerConfigs) {
        builder.layer(config);
      }

      NN model = builder.build();

      // Копируем веса
      Layer[] layers = model.layers();
      for (int i = 0; i < layers.length; i++) {
        FMatrixRMaj[] params = layers[i].parameters();
        FMatrixRMaj[] loaded = layerWeights.get(i);
        if (loaded.length != params.length) {
          throw new IOException(
            "Layer " + i + ": expected " + params.length + " parameter matrices, got " + loaded.length);
        }
        for (int p = 0; p < params.length; p++) {
          copyMatrix(loaded[p], params[p]);
        }
      }

      return model;
    }
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private void writeSchema(DataOutputStream out, Schema schema) throws IOException {
    out.writeInt(schema.elementNames().size());
    for (String name : schema.elementNames()) {
      out.writeUTF(name);
    }
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private Schema readSchema(DataInputStream in, int version) throws IOException {
    if (version == 1) {
      in.readInt(); // sampleCount, убран из схемы в VERSION = 2
    }
    int elementCount = in.readInt();
    String[] names = new String[elementCount];
    for (int i = 0; i < elementCount; i++) {
      names[i] = in.readUTF();
    }
    return Schema.of(names);
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private void writeLayer(DataOutputStream out, Layer layer) throws IOException {
    if (layer instanceof Dense dense) {
      out.writeUTF("Dense");

      // Activation
      Activation activation = dense.activation();
      out.writeUTF(activation.name());
    } else if (layer instanceof GRU) {
      out.writeUTF("GRU");
    } else if (layer instanceof LSTM) {
      out.writeUTF("LSTM");
    } else {
      throw new IOException("Unsupported layer type: " + layer.getClass().getName());
    }

    FMatrixRMaj[] params = layer.parameters();
    out.writeInt(params.length);
    for (FMatrixRMaj param : params) {
      writeMatrix(out, param);
    }
  }

  private static class LayerData {
    LayerConfig config;
    FMatrixRMaj[] params;
  }

  @WithSupport(model = "Claude Fable 5.2", onlyEdited = true)
  private LayerData readLayer(DataInputStream in, int version) throws IOException {
    LayerData data = new LayerData();
    String type = in.readUTF();

    Activation activation = null;
    if ("Dense".equals(type)) {
      activation = Activation.valueOf(in.readUTF());
    } else if (!"GRU".equals(type) && !"LSTM".equals(type)) {
      throw new IOException("Unsupported layer type: " + type);
    }

    int paramCount = version >= 3 ? in.readInt() : 2;
    if (paramCount < 1 || paramCount > 16) {
      throw new IOException("Invalid parameter count: " + paramCount);
    }
    data.params = new FMatrixRMaj[paramCount];
    for (int i = 0; i < paramCount; i++) {
      data.params[i] = readMatrix(in);
    }

    // Размер слоя восстанавливается по W: у GRU в ней три гейта подряд, у LSTM — четыре
    int weightCols = data.params[0].numCols;
    data.config = switch (type) {
      case "Dense" -> LayerConfig.dense(weightCols, activation);
      case "GRU" -> LayerConfig.gru(weightCols / 3);
      default -> LayerConfig.lstm(weightCols / 4);
    };

    return data;
  }

  private void writeMatrix(DataOutputStream out, FMatrixRMaj matrix) throws IOException {
    out.writeInt(matrix.numRows);
    out.writeInt(matrix.numCols);
    for (int i = 0; i < matrix.data.length; i++) {
      out.writeFloat(matrix.data[i]);
    }
  }

  private FMatrixRMaj readMatrix(DataInputStream in) throws IOException {
    int rows = in.readInt();
    int cols = in.readInt();
    FMatrixRMaj matrix = new FMatrixRMaj(rows, cols);
    for (int i = 0; i < matrix.data.length; i++) {
      matrix.data[i] = in.readFloat();
    }
    return matrix;
  }

  private void copyMatrix(FMatrixRMaj from, FMatrixRMaj to) {
    if (from.numRows != to.numRows || from.numCols != to.numCols) {
      throw new IllegalArgumentException("Matrix dimensions mismatch");
    }
    System.arraycopy(from.data, 0, to.data, 0, from.data.length);
  }
}
