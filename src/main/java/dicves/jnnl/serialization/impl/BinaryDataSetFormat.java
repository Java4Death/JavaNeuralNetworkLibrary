package dicves.jnnl.serialization.impl;

import dicves.jnnl.data.DataSet;
import dicves.jnnl.data.Schema;
import dicves.jnnl.serialization.DataSetFormat;
import dicves.jnnl.utility.WithSupport;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

// created by github.com/dicves-recode
// 2026 7 дек.
@WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
public class BinaryDataSetFormat implements DataSetFormat {
  private static final int VERSION = 1;
  // Структура сохранения (.jnds), поля в порядке записи:
  // magic (0x4A4E4453)        int    "JNDS" в hex
  // version (1)               int    VERSION
  // inputSchema               ...    структура схемы, как у модели
  // outputSchema              ...    та же структура
  // sequenceCount             int    количество последовательностей
  // sequence                  ...    sequenceCount раз, структура ниже
  //   steps                   int    число шагов последовательности
  //   input                   float  × steps * inputSchema.elementCount()
  //   target                  float  × steps * outputSchema.elementCount()
  // Schema                    ...
  //   elementCount            int    количество имён
  //   elementName             UTF    × elementCount
  // UTF — DataOutputStream.writeUTF: 2 байта длины + modified UTF-8.
  private static final int MAGIC = 0x4A4E4453; // "JNDS" в hex

  @Override
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public void save(DataSet dataSet, Path path) throws IOException {
    try (DataOutputStream out = new DataOutputStream(
      new BufferedOutputStream(Files.newOutputStream(path)))) {

      // Header
      out.writeInt(MAGIC);
      out.writeInt(VERSION);

      // Schemas
      writeSchema(out, dataSet.inputSchema());
      writeSchema(out, dataSet.outputSchema());

      // Sequences
      int sequenceCount = dataSet.size();
      out.writeInt(sequenceCount);
      for (int i = 0; i < sequenceCount; i++) {
        out.writeInt(dataSet.sequenceSteps(i));
        writeFloats(out, dataSet.inputSequence(i));
        writeFloats(out, dataSet.targetSequence(i));
      }
    }
  }

  @Override
  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  public DataSet load(Path path) throws IOException {
    try (DataInputStream in = new DataInputStream(
      new BufferedInputStream(Files.newInputStream(path)))) {

      // Header
      int magic = in.readInt();
      if (magic != MAGIC) {
        throw new IOException("Invalid data set file format (bad magic number)");
      }

      int version = in.readInt();
      if (version < 1 || version > VERSION) {
        throw new IOException("Unsupported data set version: " + version);
      }

      // Schemas
      Schema inputSchema = readSchema(in);
      Schema outputSchema = readSchema(in);

      int sequenceCount = in.readInt();
      if (sequenceCount < 0) {
        throw new IOException("Invalid sequence count: " + sequenceCount);
      }

      DataSet dataSet = new DataSet(inputSchema, outputSchema);
      for (int i = 0; i < sequenceCount; i++) {
        int steps = in.readInt();
        if (steps <= 0) {
          throw new IOException("Sequence " + i + ": invalid step count " + steps);
        }

        float[] input = readFloats(in, checkedLength(steps, inputSchema.elementCount(), i, "input"));
        float[] target = readFloats(in, checkedLength(steps, outputSchema.elementCount(), i, "target"));
        dataSet.addFlatSequence(input, target, steps);
      }

      return dataSet;
    }
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  private void writeSchema(DataOutputStream out, Schema schema) throws IOException {
    out.writeInt(schema.elementCount());
    for (String name : schema.elementNames()) {
      out.writeUTF(name);
    }
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  private Schema readSchema(DataInputStream in) throws IOException {
    int elementCount = in.readInt();
    if (elementCount < 0 || elementCount > 1_000_000) {
      throw new IOException("Invalid schema element count: " + elementCount);
    }

    String[] names = new String[elementCount];
    for (int i = 0; i < elementCount; i++) {
      names[i] = in.readUTF();
    }
    return Schema.of(names);
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  private void writeFloats(DataOutputStream out, float[] values) throws IOException {
    for (float value : values) {
      out.writeFloat(value);
    }
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  private float[] readFloats(DataInputStream in, int length) throws IOException {
    float[] values = new float[length];
    for (int i = 0; i < length; i++) {
      values[i] = in.readFloat();
    }
    return values;
  }

  @WithSupport(model = "DeepSeek V4.1 Flash Free", onlyEdited = false)
  private int checkedLength(int steps, int elementCount, int sequenceIndex, String part) throws IOException {
    long length = (long) steps * elementCount;
    if (length > Integer.MAX_VALUE) {
      throw new IOException(
        "Sequence " + sequenceIndex + " " + part + " is too large: " + length + " values");
    }
    return (int) length;
  }
}
